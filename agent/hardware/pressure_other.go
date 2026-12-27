//go:build !darwin

package hardware

// On Windows and Linux budgetFor uses the tighter of available memory
// and the measured commit or cgroup headroom.
func Pressure() bool { return false }
