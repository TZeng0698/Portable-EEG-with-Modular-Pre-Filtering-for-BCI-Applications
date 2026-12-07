# Portable-EEG-with-Modular-Pre-Filtering-for-BCI-Applications
A Low-cost EEG BCI implementation with modular filtering card and ADS1298. The repo contains the PCB files and a guide to design your own.
Project contains an analog front end filtering circuit with a band pass in the range of 0.1Hz-159Hz with 50Hz Notch filter ![Filtering-Circuit STL](Modular_Filter_kicad/Modular_Filter_kicad.stl). An ADC(ADS1298) motherboard circuit with ESP32 and power regulators ![Motherboard Schematic File](Motherboard/motherboard_schematic.pdf). Custom electrodes that uses pogo-pins(not the best, slightly uncomfortable) with active amplifier ![Active amplifier with pogo-pin electrodes](Active_electrode/active_electrode.stl).

Electrodes can made to fit OPENBCI's headset design, will provide the stl files in future.


![Simplified BCI block diagram](BCI_Block_Diagram.png)
