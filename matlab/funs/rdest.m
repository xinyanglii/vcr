function [rdmap, range_grid, doppler_grid] = rdest(est_channel, nifft_range, nfft_doppler, timing_offset, scs, carrier_freq, sample_rate, bistatic)

    c0 = physconst('LightSpeed');

    rdmap = ifft(est_channel, nifft_range, 1);
    rdmap = fftshift(fft(rdmap, nfft_doppler, 2), 2);

    range_acc = c0 / 2 / scs / nifft_range;
    if bistatic
        range_acc = range_acc * 2;
    end
    range_grid = (0:nifft_range-1) * range_acc;

    doppler_acc = scs / nfft_doppler * (c0 / 2 / carrier_freq);
    doppler_grid = (floor(-nfft_doppler / 2) : floor(nfft_doppler / 2) - 1) * doppler_acc;

    coarse_shift = round(timing_offset / sample_rate / range_acc * c0);
    rdmap = circshift(rdmap, coarse_shift, 1);

end
