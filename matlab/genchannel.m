%%
clear
clc
close all

rng(10)

%%
current_folder = fileparts(which('genchannel.m'));
addpath(genpath(current_folder));

deepmimo_folder = fullfile(current_folder, "DeepMIMO-5GNR");

params = read_params(fullfile(deepmimo_folder, "parameters.m"));
[DeepMIMO_dataset, dataset_params] = DeepMIMO_generator(params);

%%
dataset_folder = fullfile(deepmimo_folder, '/DeepMIMO_dataset/', dataset_params.scenario);

if dataset_params.saveDataset

    if ~isfolder(dataset_folder)
        mkdir(dataset_folder);
    end


    num_bs = dataset_params.num_active_BS;
    num_ue = dataset_params.num_user;

    rcs_min = params.ue_rcs(1);
    rcs_max = params.ue_rcs(2);

    parfor bsidx = 1: num_bs
        fprintf("BS ID: " + num2str(bsidx) + "\n");

        channel_file = fullfile(dataset_folder, ['channels_bs_', num2str(bsidx)]);

        bs2bs = DeepMIMO_dataset{bsidx}.basestation{bsidx};
        bs2bs_params = bs2bs.path_params;

        loc_bs = bs2bs.loc;

        channel_scatter = nrCDLChannel('DelayProfile','Custom', ...
                               'PathDelays', double(bs2bs_params.ToA), ...
                               'AveragePathGains', double(pow2db(bs2bs_params.power)), ...
                               'AnglesAoA', double(bs2bs_params.DoA_phi), ...
                               'AnglesZoA', double(bs2bs_params.DoA_theta), ...
                               'AnglesAoD', double(bs2bs_params.DoD_phi), ...
                               'AnglesZoD', double(bs2bs_params.DoD_theta), ...
                               'HasLOSCluster',false,...
                               'SampleDensity', Inf);

        channels_b2b = cell(1,num_ue);
        channels_b2u = cell(1,num_ue);
        locs_ue = cell(1, num_ue);

        for ueidx = 1: num_ue
            bs2ue =  DeepMIMO_dataset{bsidx}.user{ueidx};
            bs2ue_params = bs2ue.path_params;

            if bs2ue_params.LoS_status ~= 1
                continue
            end

            locs_ue{ueidx} = bs2ue.loc;

            ue_rcs = unifrnd(rcs_min, rcs_max);

            echo_delay = 2 * bs2ue_params.ToA(1);
            echo_pg = pow2db(bs2ue_params.power(1)) - 6 + ue_rcs; % double distance -6dB
            echo_AoA = bs2ue_params.DoD_phi(1);
            echo_ZoA = bs2ue_params.DoD_theta(1);
            echo_AoD = bs2ue_params.DoD_phi(1);
            echo_ZoD = bs2ue_params.DoD_theta(1);

            channels_b2b{ueidx} = nrCDLChannel('DelayProfile','Custom', ...
                                   'PathDelays', double([echo_delay, bs2bs_params.ToA]), ...
                                   'AveragePathGains', double([echo_pg, pow2db(bs2bs_params.power)]), ...
                                   'AnglesAoA', double([echo_AoA, bs2bs_params.DoA_phi]), ...
                                   'AnglesZoA', double([echo_ZoA, bs2bs_params.DoA_theta]), ...
                                   'AnglesAoD', double([echo_AoD, bs2bs_params.DoD_phi]), ...
                                   'AnglesZoD', double([echo_ZoD, bs2bs_params.DoD_theta]), ...
                                   'HasLOSCluster',false,...
                                   'SampleDensity', Inf);


            channels_b2u{ueidx} = nrCDLChannel('DelayProfile','Custom', ...
                                   'PathDelays', double(bs2ue_params.ToA), ...
                                   'AveragePathGains', double(pow2db(bs2ue_params.power)), ...
                                   'AnglesAoA', double(bs2ue_params.DoA_phi), ...
                                   'AnglesZoA', double(bs2ue_params.DoA_theta), ...
                                   'AnglesAoD', double(bs2ue_params.DoD_phi), ...
                                   'AnglesZoD', double(bs2ue_params.DoD_theta), ...
                                   'HasLOSCluster',bs2ue.LoS_status,...
                                   'SampleDensity', Inf);
        end
        save_channel(dataset_folder, bsidx, loc_bs, locs_ue, channel_scatter, channels_b2b, channels_b2u);

    end

    params_file = fullfile(dataset_folder, "dm_params");
    save(params_file, "dataset_params", "-v7.3");
end

function save_channel(dataset_folder, bsidx, loc_bs, locs_ue, channel_scatter, channels_b2b, channels_b2u)
    channel_file = fullfile(dataset_folder, ['channels_bs_', num2str(bsidx)]);
    save(channel_file, "loc_bs", "locs_ue", "channel_scatter", "channels_b2b", "channels_b2u", "-v7.3");
end
