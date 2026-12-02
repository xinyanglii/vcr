
% Reference:
% https://www.mathworks.com/help/5g/gs/map-5g-nr-physical-channels-and-signals-to-the-resource-grid.html
% https://www.mathworks.com/help/5g/gs/dl-sch-and-pdsch-transmit-and-receive-processing-chain.html
% https://www.mathworks.com/help/phased/ug/cdl-channel-model-customization-with-ray-tracing-example.html

current_folder = fileparts(which('e2esim.m'));
addpath(genpath(current_folder));
rng(10);

%% Configuration

genpdsch;

fastGeneration = true; % whether generate channel from impulse response or from end-to-end PDSCH modem simulation

carrier_freq = 28e9;
c0 = physconst('LightSpeed');

% tx waveform rescaling
if fastGeneration
    txWaveform = [1];
else
    txWaveform = txWaveform / rms(txWaveform, 'all');
end

% maximum sensing range depends on the CP length
max_estrange = waveformInfo.CyclicPrefixLengths(2)/ waveformInfo.SampleRate * c0 / 2;

read_folder = fullfile(current_folder, './DeepMIMO-5GNR/DeepMIMO_dataset/O1_28');
save_folder = fullfile(current_folder, '../data/O1_28');

plotting = false;

%% Tx/Rx antenna array
lambda = freq2wavelen(carrier_freq);

antel = phased.CosineAntennaElement('CosinePower', [2.5, 2.5]);
bstxArray = phased.NRRectangularPanelArray('ElementSet', {antel}, 'Size',[4, 4, 1, 1],'Spacing', [0.5*lambda*[1 1] 1 1]);
bsrxArray = phased.NRRectangularPanelArray('ElementSet', {antel}, 'Size',[4, 4, 1, 1],'Spacing', [0.5*lambda*[1 1] 1 1]);

uerxArray = phased.NRRectangularPanelArray('ElementSet', {antel}, 'Size',[4, 4, 1, 1],'Spacing', [0.5*lambda*[1 1] 1 1]);

nBSTx = bstxArray.getNumElements;
nBSRx = bsrxArray.getNumElements;
nUERx = uerxArray.getNumElements;

% UE beamforming config
numUERxBeams = 64;
uerxAZlim = [-45, 45];

uerxBeamAng = beamSweepAngles(numUERxBeams,uerxAZlim);
uerxStv = phased.SteeringVector('SensorArray',uerxArray);

% BS beamforming config
numBSRxBeams = 64;
bsrxAZlim = [-45, 45];

bsrxBeamAng = beamSweepAngles(numBSRxBeams,bsrxAZlim);
bsrxStv = phased.SteeringVector('SensorArray',bsrxArray);

%% Channel data

load(fullfile(read_folder, "dm_params.mat"));

num_bs = dataset_params.num_active_BS;
num_ue = dataset_params.num_user;

if ~exist(save_folder, 'dir')
    mkdir(save_folder);
end
%% E2E simulation

if ~exist('bsindices', 'var')
    bsindices = 1:num_bs;
end
for bsidx = [bsindices]

    load(fullfile(read_folder, ['channels_bs_', num2str(bsidx), '.mat']));

    num_ue_sub = num_ue;

    ue_indices = randperm(num_ue, num_ue_sub);

    for i = 1:num_ue_sub
        ueidx = ue_indices(i);

        fprintf("BS %d / %d, UE %d / %d\n", bsidx, num_bs, i, num_ue_sub);

        if isempty(channels_b2u{ueidx})
            continue;
        end

        channel_b2u = channels_b2u{ueidx};
        channel_b2b = channels_b2b{ueidx};

        release(channel_scatter)
        release(channel_b2u);
        release(channel_b2b);

        if channel_b2u.HasLOSCluster ~= 1
            continue;
        end

        if channel_b2u.PathDelays(1) * c0 > max_estrange
            continue;
        end

        save_subfolder = fullfile(save_folder, ['bs_', num2str(bsidx)]);
        if ~exist(save_subfolder, 'dir')
            mkdir(save_subfolder);
        end

        filename = fullfile(save_subfolder, ['ue_', num2str(ueidx), '.mat']);
        if exist(filename, 'file')
            continue;
        end

        tic
        bs_ori = [0, 30, 0]';
        ue_ori = [180, -30, 0]';

        % we consider 4 sectors, each covering 90 degrees out of 360 degrees,
        % which sector is activated depends on the LoS angle
        % we also assume that UE array is parallel to BS array

        losAngle = channel_b2u.AnglesAoD(1);

        if (channel_b2u.AnglesAoD(1) > -45) && (channel_b2u.AnglesAoD(1) <= 45)
            bs_ori(1) = 0;
            ue_ori(1) = 180;
        elseif (channel_b2u.AnglesAoD(1) > 45) && (channel_b2u.AnglesAoD(1) <= 135)
            bs_ori(1) = 90;
            ue_ori(1) = -90;
            losAngle = losAngle - 90;
        elseif (channel_b2u.AnglesAoD(1) > -135) && (channel_b2u.AnglesAoD(1) <= -45)
            bs_ori(1) = -90;
            ue_ori(1) = 90;
            losAngle = losAngle + 90;
        else
            bs_ori(1) = -180;
            ue_ori(1) = 0;
            if losAngle > 0
                losAngle = losAngle - 180;
            else
                losAngle = losAngle + 180;
            end
        end

        channel_scatter.TransmitAntennaArray = bstxArray;
        channel_scatter.TransmitArrayOrientation = bs_ori;
        channel_scatter.ReceiveAntennaArray = bsrxArray;
        channel_scatter.ReceiveArrayOrientation = bs_ori;
        channel_scatter.CarrierFrequency = carrier_freq;
        channel_scatter.SampleRate = waveformInfo.SampleRate;
        channel_scatter.NormalizePathGains = false;
        channel_scatter.NormalizeChannelOutputs = false;

        channel_b2b.TransmitAntennaArray = bstxArray;
        channel_b2b.TransmitArrayOrientation = bs_ori;
        channel_b2b.ReceiveAntennaArray = bsrxArray;
        channel_b2b.ReceiveArrayOrientation = bs_ori;
        channel_b2b.CarrierFrequency = carrier_freq;
        channel_b2b.SampleRate = waveformInfo.SampleRate;
        channel_b2b.NormalizePathGains = false;
        channel_b2b.NormalizeChannelOutputs = false;

        channel_b2u.TransmitAntennaArray = bstxArray;
        channel_b2u.TransmitArrayOrientation = bs_ori;
        channel_b2u.ReceiveAntennaArray = uerxArray;
        channel_b2u.ReceiveArrayOrientation = ue_ori;
        channel_b2u.CarrierFrequency = carrier_freq;
        channel_b2u.SampleRate = waveformInfo.SampleRate;
        channel_b2u.NormalizePathGains = false;
        channel_b2u.NormalizeChannelOutputs = false;

        b2u_dist = channel_b2u.PathDelays(1) * c0;

        [bs_ramap, bs_range_grid, bs_angle_grid, bs_ber] = e2eProcess(channel_b2b, ...
            txWaveform, nBSTx, bsrxBeamAng, carrier_freq, bsrxStv, ...
            waveformInfo.SampleRate, carrier, pdsch, pdschGrid, ...
            pdschBits, max_estrange, true, fastGeneration, plotting);

        [sc_ramap, sc_range_grid, sc_angle_grid, sc_ber] = e2eProcess(channel_scatter, ...
            txWaveform, nBSTx, bsrxBeamAng, carrier_freq, bsrxStv, ...
            waveformInfo.SampleRate, carrier, pdsch, pdschGrid, ...
            pdschBits, max_estrange, true, fastGeneration, plotting);

        [ue_ramap, ue_range_grid, ue_angle_grid, ue_ber] = e2eProcess(channel_b2u, ...
            txWaveform, nBSTx, uerxBeamAng, carrier_freq, bsrxStv, ...
            waveformInfo.SampleRate, carrier, pdsch, pdschGrid, ...
            pdschBits, max_estrange, false, fastGeneration, plotting);

        %% BS Receiver

        [maxval, maxind] = max(abs(bs_ramap) - abs(sc_ramap), [], 'all');
        [maxr, maxa] = ind2sub(size(bs_ramap), maxind);

        bs_range_est = bs_range_grid(maxr);
        bs_angle_est = bs_angle_grid(maxa);

        %% UE Receiver

        [maxval, maxind] = max(abs(ue_ramap), [], 'all');
        [maxr, maxa] = ind2sub(size(ue_ramap), maxind);

        ue_range_est = ue_range_grid(maxr);
        ue_angle_est = ue_angle_grid(maxa);

        fprintf("\n")
        fprintf(['============== BS ', num2str(bsidx), ', UE ', num2str(ueidx), ' ==================\n']);
        fprintf(['LOS Distance: ', num2str(b2u_dist), 'm, Angle: ', num2str(losAngle), '\n']);

        fprintf("BS est. range: " + bs_range_est + "m, est AoA: " + bs_angle_est + "\n");

        fprintf("UE est. range is " + ue_range_est + "m, est. AoA is " + ue_angle_est + "\n");

        if ~fastGeneration
            fprintf("UE mean BER is " + mean(ue_ber) + "\n");
        end

        savefile(filename, bsidx, ueidx, loc_bs, locs_ue{ueidx}, bs_ramap, sc_ramap, ue_ramap, ...
            bs_range_grid, bs_angle_grid, ue_range_grid, ue_angle_grid, ...
            b2u_dist, losAngle, bs_range_est, bs_angle_est, ue_range_est, ue_angle_est)
        toc
    end
end

%% Functions

function [ramap, rangeGrid, angleGrid, ber] = e2eProcess(channel, txWaveform, ...
    nBSTx, bsrxBeamAng, carrier_freq, bsrxStv, sampleRate, carrier, pdsch, ...
    pdschGrid, pdschBits, max_estrange, is_bs, fastGeneration, plotting)

    channelInfo = info(channel);
    maxChannelDelay = channelInfo.MaximumChannelDelay;
    txWaveform_padded = [txWaveform; zeros(maxChannelDelay,size(txWaveform,2))];
    [rxWaveform, pathGains] = channel(txWaveform_padded * ones([1, nBSTx]));
    rxWaveform = rxWaveform(channelInfo.ChannelFilterDelay + 1 : end, :);

    ramap = [];
    ber = [];

    for irb = 1:size(bsrxBeamAng, 2)
        w = bsrxStv(carrier_freq, bsrxBeamAng(:, irb));
        rxWaveform_bf = rxWaveform * conj(w);

        if fastGeneration
            estChGrid = fft(rxWaveform_bf, 4096);
            [rdmap, range_grid, doppler_grid] = rdest(estChGrid, 4096, 16, 0, ...
                carrier.SubcarrierSpacing*1e3, carrier_freq, sampleRate, ~is_bs);
        else
            [rdmap, range_grid, doppler_grid, pdschEq, dlschLLRs] = pdsch_receiver(rxWaveform_bf, ...
                sampleRate, carrier, pdsch, pdschGrid, carrier_freq, is_bs);

            demodbits = dlschLLRs{1} <= 0;
            ber = [ber, biterr(pdschBits, demodbits) / length(pdschBits)];
        end

        ramap = [ramap, rdmap(:,7)];

    end
    range_acc = range_grid(2) - range_grid(1);
    range_indmax = round(max_estrange / range_acc);

    rangeGrid = range_grid(1:range_indmax);
    ramap = ramap(1:range_indmax, :);
    angleGrid = bsrxBeamAng(1,:);

    if plotting
        [agg, rgg] = meshgrid(angleGrid, rangeGrid);
        figure,
        surf(agg, rgg, abs(ramap),'EdgeColor', 'none')
        view(0,90);
        xlabel('AoA (degree)')
        ylabel('Range (m)')
    end
end

function savefile(filename, bsidx, ueidx, bs_loc, ue_loc, bs_ramap, sc_ramap, ue_ramap, ...
    bs_range_grid, bs_angle_grid, ue_range_grid, ue_angle_grid, ...
    b2u_dist, b2u_angle, bs_range_est, bs_angle_est, ue_range_est, ue_angle_est)

    save(filename, 'bsidx', 'ueidx', 'bs_loc', 'ue_loc', 'bs_ramap', 'sc_ramap', 'ue_ramap', ...
        'bs_range_grid', 'bs_angle_grid', 'ue_range_grid', 'ue_angle_grid', ...
        'b2u_dist', 'b2u_angle', 'bs_range_est', 'bs_angle_est', 'ue_range_est', 'ue_angle_est');
end
