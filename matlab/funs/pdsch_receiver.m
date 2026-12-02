function [rdmap, range_grid, doppler_grid, pdschEq, dlschLLRs] = pdsch_receiver(rxWaveform, sampleRate, carrier, pdschConfig, pdschGrid, carrier_freq, is_bs)

    [pdschIndices,pdschInfo] = nrPDSCHIndices(carrier,pdschConfig);
    dmrsIndices = nrPDSCHDMRSIndices(carrier,pdschConfig);
    dmrsSymbols = nrPDSCHDMRS(carrier,pdschConfig);

    %% Timing Synchronization and Demodulation
    % no timing synchronization
    offset = 0; % initial offset
    rxWaveform = rxWaveform(1+offset:end,:);
    rxGrid = nrOFDMDemodulate(carrier,rxWaveform);

    %% Channel Estimation and Equalization
    if is_bs
        [estChGrid,noiseEst] = nrChannelEstimate(carrier,rxGrid,dmrsIndices,dmrsSymbols,'CDMLengths',pdschConfig.DMRS.CDMLengths);
        bistatic = false;
    else
        [estChGrid,noiseEst] = nrChannelEstimate(carrier,rxGrid,dmrsIndices,dmrsSymbols,'CDMLengths',pdschConfig.DMRS.CDMLengths);
        bistatic = true;
    end

    [pdschRx,pdschHest] = nrExtractResources(pdschIndices,rxGrid,estChGrid);
    [pdschEq,csi] = nrEqualizeMMSE(pdschRx,pdschHest,noiseEst);

    %% Decoding
    [dlschLLRs,rxSymbols] = nrPDSCHDecode(carrier,pdschConfig,pdschEq,noiseEst);

    %% Periodogram based Range-Doppler map
    scs = carrier.SubcarrierSpacing * 1e3;
    nifft_range = 4096;
    nfft_doppler = 16;

    [rdmap, range_grid, doppler_grid] = rdest(estChGrid, nifft_range, nfft_doppler, offset, scs, carrier_freq, sampleRate, bistatic);
end
