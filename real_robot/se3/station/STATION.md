# What SE3 provides on the station PC

1. **`StationIO`** (`station_io_template.py`, about 40 lines on the station SDK), with four methods:
   - `read()`: both arms' six joint angles (rad, joint1..6 as `/arms/<arm>/position`) and the gripper (0 closed .. 1 open);
   - `command(targets, 0.05)`: one 0.05 s step to joint targets, interpolated at the station's control rate;
   - `images()`: the latest RGB frames of `topdown`, `wrist_left` and `wrist_right`, 360 x 640;
   - `close()`.

   **Conventions:** as in the recordings. World frame at the left arm's base; the right arm's base at y = -0.61 m.

   **Safety:** keep the station's own safety layer and e-stop active. The RUA-RSI adapter adds its own limits:
   - joint-rate limit;
   - workspace box, 10 cm minimum distance between the two tool points, floor;
   - stall stop;
   - speed factor.

2. **The link server**, from the package root on the station PC (Python 3.10+, `pip install -r requirements.txt`):
   ```bash
   PYTHONPATH=code:station python -m rua_rsi.se3.station_link serve --io station:station_io_template:StationIO \
       --port 7071 --key-file link.key
   ```
   - On first run it writes `link.key`; copy that file to the RUA-RSI side.
   - The link listens on 127.0.0.1 only; reach it through an SSH tunnel.
   - If the RUA-RSI side disconnects, the arms hold position.

3. **Optional: the topdown camera pose.**
   - The topdown camera pose in each task's `frames/topdown_t0_calib.json` was fitted to the robot in the first frame. It is
     off by about 3–9 cm on the far side of the table.
   - If SE3 has a calibrated pose for this camera, pass it with `--topdown-calib` (same JSON format).
