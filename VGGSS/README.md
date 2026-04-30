# Directory guide for VGGSound
```commandline
├── VGGSound/
|   ├── audio
|   |   └── ...
|   |   └── *** .wav 
|   ├── frames
|   |   └── ...
|   |   └── *** .jpg 
|
├── VGGSynth1/
|   ├── audio
|   |   └── ...
|   |   └── *** .wav 
|   ├── frames
|   |   └── ...
|   |   └── *** .jpg 
├── VGGSynth2/
|   ├── audio
|   |   └── ...
|   |   └── *** .wav 
|   ├── frames
|   |   └── ...
|   |   └── *** .jpg 
```
All .wav files sampled 16k

## Important
Official annotations (bounding box) are based on the 125th frame of a 25fps video for each file, not the exact center frame.