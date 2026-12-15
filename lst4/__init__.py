"""latentsync-t4 v2: long-video LatentSync 1.6 on one free 16 GB T4.

The pipeline has three stages. Each one writes to a work directory and can be resumed:

  prepare   CPU only. Probe the source, build the global timeline, run one continuous face-tracking pass,
            cache aligned 512 px faces, and extract one global 50 Hz Whisper feature track.
  generate  GPU. Sequential, isolated worker processes, one per 320-frame chunk. Outputs are cached
            atomically with checksums, so an interrupted run continues from the next missing chunk.
  preview   Restores the generated faces into the 25 fps frames and muxes the audio once (day-2 check).
            Source-rate composition comes later.
"""

__version__ = "2.0.0.dev0"
