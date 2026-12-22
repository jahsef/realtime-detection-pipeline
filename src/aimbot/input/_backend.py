"""The win32api / win32con surface the input code uses, for the current OS.

On Windows these are pywin32's modules. On Linux, _linux_input provides the same
names (GetAsyncKeyState, mouse_event, VkKeyScan, VK_* / MOUSEEVENTF_* with Windows'
values) on top of evdev, so the input classes and their tests are the same on both.
"""
import sys

if sys.platform == "win32":
    import win32api, win32con  # noqa: E401
else:
    from ._linux_input import win32api, win32con  # noqa: F401
