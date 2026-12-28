package main

import (
	"errors"
	"os"
	"unsafe"

	"golang.org/x/sys/windows"
)

// Create a protected directory with one inheritable full-access ACE for
// this user. Reject an existing directory with a different access policy.
func privateSDKDirectory(path string, create bool) bool {
	user, err := windows.GetCurrentProcessToken().GetTokenUser()
	if err != nil {
		return false
	}
	want, err := windows.SecurityDescriptorFromString("D:P(A;OICI;FA;;;" + user.User.Sid.String() + ")")
	if err != nil {
		return false
	}
	if create {
		p, err := windows.UTF16PtrFromString(path)
		if err != nil {
			return false
		}
		sa := windows.SecurityAttributes{SecurityDescriptor: want}
		sa.Length = uint32(unsafe.Sizeof(sa))
		if err := windows.CreateDirectory(p, &sa); err != nil && !errors.Is(err, windows.ERROR_ALREADY_EXISTS) {
			return false
		}
	}
	info, err := os.Lstat(path)
	if err != nil || !info.IsDir() {
		return false
	}
	sd, err := windows.GetNamedSecurityInfo(path, windows.SE_FILE_OBJECT, windows.DACL_SECURITY_INFORMATION)
	return err == nil && sd.String() != "" && sd.String() == want.String()
}
