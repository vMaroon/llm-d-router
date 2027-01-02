/*
Copyright 2026 The llm-d Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package kvblock

import (
	"math/bits"
	"testing"

	"github.com/stretchr/testify/require"
)

// TestEntrySetsKeepListsWithTheSameHash holds three lists that have the same hash and
// releases them in every order. Each list must keep finding its own set until then.
func TestEntrySetsKeepListsWithTheSameHash(t *testing.T) {
	// hashEntries folds the group last, so a group can be chosen that makes two lists
	// collide.
	beforeGroup := func(e EntryRef) uint64 {
		hi, lo := bits.Mul64(1^uint64(e.PodOrdinal)<<32, 0x9e3779b97f4a7c15)
		return hi ^ lo
	}
	lists := [3][]EntryRef{{{PodOrdinal: 1}}, {{PodOrdinal: 2}}, {{PodOrdinal: 3}}}
	for i := range lists {
		e := &lists[i][0]
		e.GroupIdx = GroupID(beforeGroup(lists[0][0]) ^ beforeGroup(*e)) //#nosec G115 -- test data
		require.Equal(t, hashEntries(lists[0]), hashEntries(lists[i]))
	}

	for _, order := range [][3]int{{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}} {
		table := newEntrySets()
		held := map[int]*entrySet{}
		for i, list := range lists {
			held[i] = table.of(list)
			table.hold(held[i])
		}
		for _, released := range order {
			for i, set := range held {
				require.Equal(t, lists[i], set.entries)
				require.Same(t, set, table.of(lists[i]), "order %v", order)
			}
			require.EqualValues(t, len(held), table.count.Load(), "order %v", order)
			table.release(held[released])
			delete(held, released)
		}
		require.Empty(t, table.byHash, "order %v", order)
		require.Zero(t, table.slots.Load())
	}
}
