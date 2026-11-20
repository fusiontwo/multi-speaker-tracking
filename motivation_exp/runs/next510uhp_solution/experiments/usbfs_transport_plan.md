# Scoped USBFS transport comparison — prepared, NOT executed

Purpose: bypass ALSA / snd-usb-audio for one same-branch pair while retaining the
same Linux xHCI controller, NEXT-510UHP, devices, layout, native format and quiet
volume. libusb's Linux backend submits ISO_ASAP transfers. This tests a new
transport/control variable; it is not another ALSA buffer-size repetition.

Targets: only `1-4.4.3.1.1.1` and `1-4.4.3.1.1.2`, VID:PID `4c4a:4155`.
UMA-16 and all other devices are excluded. No USB reset, module unload, driver
patch, kernel option, persistent udev rule or system-wide service restart.

Prepared binary: `bin/usbfs_pair_test` built with GCC `-O2 -Wall -Wextra -Werror`.
Sources and official libusb v1.0.27 header are retained. Input: two 7 s files,
48 kHz stereo PCM16, maximum source amplitude 0.06, hardware volume kept at25%.
Four 120 ms codes per source after 2.2 s silent preroll. UMA captures 12 s.
Each endpoint uses192 bytes/ms,8 packets/URB,8 URBs queued.

Temporary effect: the audio interfaces of those two speakers are detached from
the kernel driver and claimed by libusb. Their ALSA/PipeWire entries may briefly
disappear and card numbers may change. C cleanup sets alternate0, releases the
interface and reattaches the audio driver on ordinary completion, SIGINT and
SIGTERM. The Python wrapper finds the returning card by USB path and sets the
user's desired quiet PCM25%. No signal is playing during restoration.

Privileged operation: a local sudo helper grants the current user read/write
access to ONLY these two `/dev/bus/usb` nodes for at most10 minutes. It keeps the
original ACLs in memory and restores them on DONE, timeout or interrupt.
This is necessary because those nodes are root-owned and current write access
is denied. Passwords are entered only in the local terminal, never in chat.

Run after user approval:

```bash
sudo python3 /home/yereum/proj/multi-speaker/motivation_exp/runs/next510uhp_solution/src/grant_scoped_usbfs_access.py
```

The agent then runs `usbfs_transport_trial.py --execute-approved` as the ordinary
user while the helper remains waiting. Compilation alone is not validation.
Results must include actual acoustic code detection, ISO completion statistics,
all driver restoration results and current quiet volume.

If interrupted by SIGKILL or device unplug, automatic driver restoration is not
guaranteed. Check only those paths' `:1.0/driver` and `:1.1/driver`; rebind their
audio interfaces to `snd-usb-audio` if missing. No broad driver restart is needed.
The access helper should be interrupted normally to restore ACLs. Existing raw
captures and all logs are preserved.
