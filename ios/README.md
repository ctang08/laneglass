# Recording iPhone video, GPS and motion

## Install Carthing GPS

Open [CarthingGPS.xcodeproj](CarthingGPS.xcodeproj) in Xcode and select
the **CarthingGPS** target. In **Signing & Capabilities**, select your team
and set a unique bundle identifier if needed. Choose an iPhone running
iOS 17 or later and run the app. The simulator can check the build, but
recording requires a physical phone.

## Plan a route on iPhone

In **Carthing GPS**, tap **Plan a route** before or during a streaming session.
Allow location access, enter an address or place, and tap **Search**. Pick a
destination, compare any available routes, review the turn list, and tap
**Use this route**. The map and selected route appear above the recording
controls. Planning works before you connect the Mac and needs internet access.

**View or change route** opens the current plan. **Recalculate from here**
requests new options from the current position. Confirm the new selection
with **Use this route**. **Cancel** keeps the previous plan. **Clear route**
removes it without stopping the sensor stream.

The picker recalculates Apple options manually. Ordinary recording leaves
the selected route on the iPhone. The recorder's optional `--route` flag still
accepts an independently supplied route file.

## Live ribbon on the Mac

With **USB** selected, tap **Start streaming** and keep Carthing GPS open. Run
`.venv/bin/python rendering/live_navigation.py` from the project root.
Choose **Plan a route** and confirm with **Use this route** while parked.
The Mac uses the destination and the latest GPS fix to calculate its own
OpenStreetMap route. Choosing another Apple route to the same destination
does not direct Valhalla to use that particular route.

The Mac checks for a better route to the same destination after three
reliable moving fixes fail to match. During live USB preview the
app shows the Mac's active line, including automatic reroutes. Opening
the planner still shows Apple route options. Disconnecting restores the
Apple preview.

The preview requests destination updates with `D`, then rear video with `V`.
The app sends a version 1 `destination` JSON line on subscription and on each
selection change. Its `point` contains `latitude` and `longitude` or is null
when cleared. The optional `map_request` integer opts into replies. The Mac
sends `L`, a four-byte big-endian payload length and JSON containing the
same `request`, a `rerouted` flag and up to 2,048 `points` in longitude,
latitude order. Only the displayed line is sampled. No Apple route samples
are requested. Live preview follows phone rotation. The standalone recorder
locks the dimensions at startup.

Mount in landscape. The ribbon waits for GPS course and current motion data.
See [live preview instructions](../README.md#live-usb-preview) for status,
limitations and controls. To save both camera and ribbon videos with the
sensor logs and local route, run the preview with `--record`. Recording begins
on the first landscape frame. Keep the mount fixed until recording ends.

## Temporary USB route check

Select **Use this route**, connect by USB, and tap **Start streaming**.
Run one of the following commands from the project root.

```sh
.venv/bin/python captures/record_drive.py --usb --check-route
.venv/bin/python captures/record_drive.py --usb --inspect-route
```

Both commands request up to 128 points, evenly spaced by vertex index,
including both endpoints. They disconnect USB before checking the points
in an in-memory SQLite table. The first command reports aggregate counts.
The second displays coordinates in an interactive terminal. Use **n** and
**p** to page, then **Enter** to close the view and discard the table.
Neither opens the camera or creates a drive folder. Avoid terminal logging
or screen capture if you want the coordinates to stay private.

For a summary alongside a real recording, use `--usb --sample-route`.
This checks the current selection on connection and on route changes.
Normal video, GPS and motion files are saved. No sampled route is written
to those files. Sampling is opt-in and USB-only. Temporary storage doesn't
grant additional rights under [Apple's terms, Attachment 6](https://developer.apple.com/support/terms/apple-developer-program-license-agreement/).

## Start recording

While parked, mount the iPhone firmly in landscape with the rear camera
facing the road. Connect it to the Mac with a USB data cable, open Carthing GPS,
select **USB**, and tap **Start streaming**. Keep the app in the foreground
and the Mac awake. The Mac starts and stops `iproxy` automatically
(`brew install libusbmuxd` if needed).

From the project root, check the delivered sample rate without saving sensor
data or opening the camera.

```sh
.venv/bin/python captures/record_drive.py --usb --check-motion
```

The app requests 100 Hz. The phone displays its sampling rate, while the Mac
measures the samples it received over two seconds of sensor time. A gap in
sequence numbers indicates missing messages. For a separate GPS check use
`--check-gps`. The app waits for another connection after each check.

For a first test, record ten seconds while parked.

```sh
.venv/bin/python captures/record_drive.py --usb --duration 10
```

Allow camera access in Carthing GPS when prompted. Check the rear camera preview
and look for the recording dimensions and the Core Motion message on the Mac.
Review the saved clip, timestamp rows, GPS fixes and motion sample count.
The app waits for the next recording after the command finishes.

For an unlimited recording, run the following command.

```sh
.venv/bin/python captures/record_drive.py --usb
```

Carthing GPS uses AVFoundation to capture the rear wide camera at a target of 720p
and 30 fps, fixing rotation at startup. It streams JPEG frames over the same
USB connection as GPS and motion. There is no audio or local video copy on
the phone. The Mac creates a drive after receiving a valid GPS fix and a
decodable frame. The optional duration starts at that frame. Press Ctrl+C
on the Mac to finalize the MP4, then tap **Stop streaming** on the phone.
If the cable disconnects or the app goes into the background, the Mac
finalizes the current clip. Start another recording after reconnecting.

For the previous Mac camera workflow, use `--usb --mac-camera` with an
optional `--camera INDEX`. Wi-Fi continues to send only GPS and motion.
Enter the Mac's IPv4 address in the app and omit `--usb` to record using
the Mac camera on a trusted network.

## Reading a drive

Each drive gets a timestamped folder under `captures/drives/unseen_data/`. Use `timestamps.csv` for the timing
of `video.mp4`. GPS fixes go to `gps.csv`. The first valid motion sample
creates `imu.csv`. GPS-only senders work without motion data.

For USB iPhone video, `timestamps.csv` includes `sequence`, `uptime_ns` and
`phone_unix_ns` alongside the frame index and Mac receipt times. Match
camera and IMU samples by `uptime_ns` on the same phone. Compare
`phone_unix_ns` to GPS `timestamp_ms` multiplied by 1,000,000. The camera
time comes from each sample's presentation timestamp converted to the
phone's host clock. Sequence gaps can indicate drops from capture or USB
backpressure. The MP4 plays at a constant nominal frame rate, so use the CSV
for actual frame intervals.

| Motion columns | Meaning |
| --- | --- |
| `elapsed_ns`, `unix_ns` | Mac receipt time on the same timeline as GPS and frames |
| `uptime_ns` | Core Motion measurement time since phone boot, in nanoseconds |
| `phone_unix_ns` | Estimated measurement time anchored to the phone clock when the stream starts |
| `session`, `sequence` | New UUID and sample counter for every motion stream, including reconnects |
| `accel_*_m_s2`, `gravity_*_m_s2` | Gravity-corrected acceleration and the separate gravity vector in m/s² |
| `gyro_*_rad_s` | Core Motion rotation rate in radians per second |
| `quat_x`, `quat_y`, `quat_z`, `quat_w` | Core Motion attitude quaternion in the xArbitraryZVertical reference frame |

Vectors follow the phone's axes. The initial horizontal direction is arbitrary
and resets with each session. Calibrate the mount before interpreting axes as
vehicle motion. Use differences in `uptime_ns` for motion integration. Phone
and Mac clocks may differ, and camera and transmission delays are uncalibrated.
