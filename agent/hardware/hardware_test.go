package hardware

import (
	"encoding/json"
	"runtime"
	"strings"
	"testing"
	"testing/fstest"
)

func TestDetect(t *testing.T) {
	p := Detect()
	if p.OS != runtime.GOOS || p.Arch != runtime.GOARCH || p.Threads != runtime.NumCPU() {
		t.Fatal("wrong process platform")
	}
	if p.TotalMiB <= 0 || p.AvailableMiB < 0 || p.AvailableMiB > p.TotalMiB {
		t.Fatal("invalid memory snapshot")
	}
	if n := AvailableMiB(); n < 0 || n > p.TotalMiB {
		t.Fatal("invalid memory estimate")
	}
	if p.CPU != label(p.CPU) || p.GPU != label(p.GPU) {
		t.Fatal("unsanitized hardware label")
	}
	raw, err := json.Marshal(p)
	var fields map[string]any
	if err != nil || json.Unmarshal(raw, &fields) != nil || len(fields) != 7 {
		t.Fatal("unexpected hardware fields")
	}
	for _, key := range []string{"os", "arch", "cpu", "threads", "totalMiB", "availableMiB", "gpu"} {
		if _, ok := fields[key]; !ok {
			t.Fatalf("missing field %s", key)
		}
	}
}

func TestLabelsAndUnits(t *testing.T) {
	if label("  CPU   model\tname ") != "CPU model name" {
		t.Fatal("label spacing")
	}
	for _, bad := range []string{"model\x00extra", "\xff", strings.Repeat("X", 97), "label\u202e"} {
		if label(bad) != "" {
			t.Fatal("invalid label accepted")
		}
	}
	if mib(1<<20-1) != 0 || mib(7<<20+9) != 7 {
		t.Fatal("unexpected MiB rounding")
	}
}

func file(text string) *fstest.MapFile { return &fstest.MapFile{Data: []byte(text)} }

func TestLinuxProperties(t *testing.T) {
	f := fstest.MapFS{
		"proc/cpuinfo":                      file("processor : 0\nmodel name : Example CPU\nSerial : ignored\n"),
		"sys/class/drm/card0/device/vendor": file("unknown"),
		"sys/class/drm/card0/device/device": file("invalid"),
		"sys/class/drm/card1/device/vendor": file("0x1002\n"),
		"sys/class/drm/card1/device/device": file("0x67df\n"),
		"proc/meminfo":                      file("MemTotal: 1048576 kB\nMemFree: 64 kB\nMemAvailable: 524288 kB\n"),
	}
	cpu, gpu := linuxLabels(f)
	if label(cpu) != "Example CPU" || gpu != "AMD (1002:67df)" {
		t.Fatal("model parsing failed")
	}
	total, available := linuxMemory(f)
	if mib(total) != 1024 || mib(available) != 512 {
		t.Fatal("wrong Linux units")
	}
	delete(f, "sys/class/drm/card1/device/vendor")
	if _, gpu = linuxLabels(f); gpu != "" {
		t.Fatal("invented GPU label")
	}
	for _, bad := range []string{"-1 kB", "1024 bytes", "18446744073709551615 kB", ""} {
		f["proc/meminfo"] = file("MemTotal: 1048576 kB\nMemAvailable: " + bad + "\n")
		if _, free := linuxMemory(f); free != 0 {
			t.Fatal("bad availability accepted")
		}
	}
}

func TestCgroupLimits(t *testing.T) {
	f := fstest.MapFS{
		cgroups + "/cgroup.controllers":          file("memory cpu"),
		"proc/self/cgroup":                       file("0::/parent/child\n"),
		cgroups + "/parent/child/memory.max":     file("1200\n"),
		cgroups + "/parent/child/memory.current": file("700\n"),
		cgroups + "/parent/memory.max":           file("max\n"),
		cgroups + "/parent/memory.high":          file("4000\n"),
		cgroups + "/parent/memory.current":       file("3800\n"),
	}
	if cgroupHeadroom(f, 600) != 200 || cgroupHeadroom(f, 100) != 100 {
		t.Fatal("parent or host limit ignored")
	}
	f[cgroups+"/parent/memory.high"] = file("max")
	if cgroupHeadroom(f, 600) != 500 {
		t.Fatal("child limit ignored")
	}
	for _, bad := range []string{"1200", "1500", "bad", "-1"} {
		f[cgroups+"/parent/child/memory.current"] = file(bad)
		if cgroupHeadroom(f, 600) != 0 {
			t.Fatal("invalid usage or underflow")
		}
	}
	f["proc/self/cgroup"] = file("0::/../other")
	if cgroupHeadroom(f, 600) != 0 {
		t.Fatal("invalid group accepted")
	}
	f["proc/self/cgroup"] = file("0::/\n")
	f[cgroups+"/memory.max"] = file("350")
	f[cgroups+"/memory.current"] = file("100")
	if cgroupHeadroom(f, 600) != 250 {
		t.Fatal("root cgroup limit ignored")
	}
}

func BenchmarkDetect(b *testing.B) {
	for b.Loop() {
		Detect()
	}
}

func BenchmarkAvailableMiB(b *testing.B) {
	for b.Loop() {
		AvailableMiB()
	}
}
