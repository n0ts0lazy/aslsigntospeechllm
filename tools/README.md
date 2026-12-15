# Optional maintainer scripts

These are standalone research tools. Some scripts start work immediately on import. Keep them out of application imports and test discovery. Run only the intended script from the repository root with the project environment. Review paths, storage, hardware and available memory first.

- **acquisition** contains catalogue builders and download utilities. They require existing source metadata and access permissions. Some use requests, yt-dlp, FFmpeg and FFprobe separately from the pilot environment. The How2Sign link list and MS-ASL candidate list are local inputs. Use the shared data root configured in [storage_paths.py](../storage_paths.py). Download scripts may replace partial transfers. Catalogue builders update local inventories.
- **archive** contains the local packer for the original media. Check free space and archive naming before use. See [verify_archive.py](../verify_archive.py).
- **capacity** contains the synthetic decoder probes behind the [capacity study](../CAPACITY.md). They require local weights and the stack probe also needs the local vocabulary selection.
- **int8_check** compares visual precision and storage throughput. Some probes require training media. They are independent of the pilot.

The probes are experimental and may allocate substantial GPU memory. Keep their reports under the ignored runs directory. None of these tools is needed for [inference development](../teammate.md).
