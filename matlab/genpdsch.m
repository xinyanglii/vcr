%% Configuration
carrier = nrCarrierConfig("SubcarrierSpacing", 120, ...
                          "NSizeGrid", 275); % FR2, n257, maximum 400MHz

pdsch = nrPDSCHConfig("Modulation", "16QAM", ...
                      "MappingType","A", ... % slot wise scheduling
                      "PRBSet", 0:carrier.NSizeGrid-1); % Full band

pdsch.DMRS.NumCDMGroupsWithoutData = 2; % 1 for data interleaved with DMRS
[pdschIndices,pdschInfo] = nrPDSCHIndices(carrier,pdsch);
dmrsIndices = nrPDSCHDMRSIndices(carrier,pdsch);

%% PDSCH Generation

pdschBits = randi([0 1],pdschInfo.G,1);
pdschSymbols = nrPDSCH(carrier,pdsch,pdschBits);

dmrsSymbols = nrPDSCHDMRS(carrier,pdsch);

%% Resource Grid

pdschGrid = nrResourceGrid(carrier);
pdschGrid(pdschIndices) = pdschSymbols;
pdschGrid(dmrsIndices) = dmrsSymbols;

%% OFDM Modulation

[txWaveform,waveformInfo] = nrOFDMModulate(carrier,pdschGrid);

