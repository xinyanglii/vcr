function beamAng = beamSweepAngles(numBeams, azRange)
%BEAMSWEEPANGLES Azimuth and elevation angles of an azimuth beam sweep.
%   beamAng = beamSweepAngles(numBeams, azRange) returns a 2-by-numBeams matrix.
%   Row 1 holds numBeams azimuth angles, evenly spaced over azRange = [azMin azMax],
%   with the last one at azMax. Row 2 holds the elevation angle, 0 for every beam.

    separation = (azRange(2) - azRange(1)) / numBeams;
    azimuth = azRange(1) + separation:separation:azRange(2);
    beamAng = [azimuth; zeros(1, numBeams)];
end
