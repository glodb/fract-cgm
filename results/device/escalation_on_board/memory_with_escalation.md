# Flash and static RAM with the escalation step (bytes)

Source: `idf.py size` outputs in `memory_raw/` (new builds) and `results/device/memory_raw/` (old Step 6 builds). Built by `code/memory_table.py`.

|                                                  |   image |   Flash Code .text |   Flash Data .rodata |   IRAM .text |   DIRAM .text |   DIRAM .data |   DIRAM .bss |   static RAM (.data+.bss) |
|:-------------------------------------------------|--------:|-------------------:|---------------------:|-------------:|--------------:|--------------:|-------------:|--------------------------:|
| baseline (old)                                   |  196800 |              91364 |                40336 |        15356 |         37803 |         10520 |         2224 |                     12744 |
| stage 1 16 KB arena (old, Step 6)                |  251616 |             127704 |                58620 |        15356 |         37959 |         10552 |        20104 |                     30656 |
| stage 1 2 KB arena (old, Step 6)                 |  251616 |             127704 |                58620 |        15356 |         37959 |         10552 |         5768 |                     16320 |
| baseline (rebuilt in new folder)                 |  196800 |              91364 |                40336 |        15356 |         37803 |         10520 |         2224 |                     12744 |
| stage 1 16 KB, control (escalation compiled out) |  251808 |             127840 |                58668 |        15356 |         37959 |         10552 |        20104 |                     30656 |
| stage 1 16 KB, WITH escalation                   |  252224 |             128264 |                58668 |        15356 |         37959 |         10552 |        20424 |                     30976 |
| stage 1 2 KB, control                            |  251808 |             127840 |                58668 |        15356 |         37959 |         10552 |         5768 |                     16320 |
| stage 1 2 KB, WITH escalation                    |  252224 |             128264 |                58668 |        15356 |         37959 |         10552 |         6088 |                     16640 |
| full test firmware, control                      |  374240 |             161872 |               142660 |        15356 |         42331 |         10592 |        74360 |                     84952 |
| full test firmware, WITH escalation              |  375104 |             162728 |               142676 |        15356 |         42331 |         10592 |        75080 |                     85672 |
