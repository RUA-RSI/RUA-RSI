"""Placeholder h5py for RoboDojo runs on Windows (RUA-RSI).

Isaac Sim's isaacsim.sensors.rtx ships its own hdf5.dll; Windows reuses a loaded DLL by name, so the real h5py and Kit
cannot both load theirs in one process (h5py fails with 0xc0000139, or Kit hangs if h5py loads first). Isaac Lab only
imports h5py at module level for dataset recording, which these evaluation runs never use. Any real use fails loudly.
"""


def __getattr__(name):
    raise ImportError(f"h5py is stubbed out in RUA-RSI's RoboDojo runs on Windows (h5py.{name} was used)")
