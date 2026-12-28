package main

import (
	"bytes"
	"testing"
)

func TestCatalogResidentPatch(t *testing.T) {
	for _, m := range shapes {
		t.Run(m.id, func(t *testing.T) {
			f := byte(m.first)
			empty := expertBank{}
			load := append(catalogHeader(t, cacheLoad, m), f, 1, f, 2, f, 3)
			bank, _, err := empty.plan("catalog", load)
			if err != nil {
				t.Fatal(err)
			}
			patch := func(items ...byte) []byte { return append(catalogHeader(t, cachePatch, m), items...) }
			body := patch(2, f+1, 4, 0, f, 5)
			next, n, err := bank.plan("catalog", body)
			if err != nil || n != 1 || !bytes.Equal([]byte(next.coords), []byte{f, 5, f, 2, f + 1, 4}) || next.size != bank.size || next.slots != 3 {
				t.Fatal("A patch must preserve the allocation, untouched slots and physical order.")
			}
			if !bytes.Equal([]byte(bank.coords), load[cacheHeader:]) {
				t.Fatal("The previous state changed before commit.")
			}
			restored, _, err := next.plan("catalog", patch(0, f, 1, 2, f, 3))
			if restored != bank || err != nil {
				t.Fatal("Vacated coordinates should be reusable.")
			}
			reject := func(b expertBank, work string, msg []byte) {
				t.Helper()
				if candidate, n, err := b.plan(work, msg); candidate != b || n != 0 || err == nil {
					t.Fatal("An invalid patch changed the bank.")
				}
			}
			reject(empty, "catalog", body)
			reject(bank, "stage", body)
			reject(next, "catalog", body)
			for _, msg := range [][]byte{
				patch(), patch(0), patch(0, 1), patch(0, f, 1), patch(0, f, 3),
				patch(3, f, 4), patch(0, f, 5, 0, f, 6), patch(2, f, 5, 0, f, 5),
				patch(1, byte(m.layers), 4), patch(1, f, byte(m.experts)),
				append(catalogHeader(t, cachePatch, shapes[3-m.code]), 1, f+1, 5),
			} {
				reject(bank, "catalog", msg)
			}
			if f == 1 {
				reject(bank, "catalog", patch(0, 0, 4))
			}
			body[2] ^= 1
			reject(bank, "catalog", body)
		})
	}
}
