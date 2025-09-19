#!/usr/bin/env python3
"""
TLE Satellite Propagator

This program takes a Two-Line Element (TLE) and propagates the satellite orbit
using the SGP4 model, outputting ECEF position and velocity vectors at 1-second intervals.

Requirements:
    pip install sgp4 numpy python-dateutil pyerfa

Usage:
    python tle_propagator.py
"""

import numpy as np
from datetime import datetime, timedelta
from sgp4.api import Satrec
from sgp4 import omm
import math
import erfa

def tle_to_ecef_propagator(tle_line1, tle_line2, start_time, duration_seconds):
    """
    Propagate a satellite orbit from TLE data and output ECEF coordinates.

    Args:
        tle_line1 (str): First line of TLE
        tle_line2 (str): Second line of TLE
        start_time (datetime): Start time for propagation
        duration_seconds (int): Duration of propagation in seconds

    Returns:
        list: List of tuples containing (time, position_ecef, velocity_ecef)
    """

    # Create satellite object from TLE
    satellite = Satrec.twoline2rv(tle_line1, tle_line2)

    results = []

    for i in range(duration_seconds + 1):
        # Calculate time offset
        current_time = start_time + timedelta(seconds=i)

        # Convert to Julian date for SGP4
        jd = julian_date(current_time)
        fr = julian_fraction(current_time)

        # Propagate satellite position (returns TEME coordinates)
        error, position_teme, velocity_teme = satellite.sgp4(jd, fr)

        if error != 0:
            print(f"SGP4 error at time {current_time}: {error}")
            continue

        # Convert TEME to ECEF (approximate conversion)
        position_ecef, velocity_ecef = teme_to_ecef(
            position_teme, velocity_teme, current_time
        )

        results.append((current_time, position_ecef, velocity_ecef))

        # Print results
        print(f"Time: {current_time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Position ECEF (km): [{position_ecef[0]:.6f}, {position_ecef[1]:.6f}, {position_ecef[2]:.6f}]")
        print(f"Velocity ECEF (km/s): [{velocity_ecef[0]:.6f}, {velocity_ecef[1]:.6f}, {velocity_ecef[2]:.6f}]")
        print("-" * 80)

    return results

def julian_date(dt):
    """Convert datetime to Julian date."""
    a = (14 - dt.month) // 12
    y = dt.year + 4800 - a
    m = dt.month + 12 * a - 3

    jdn = dt.day + (153 * m + 2) // 5 + 365 * y + y // 4 - y // 100 + y // 400 - 32045

    return jdn + (dt.hour - 12) / 24.0 + dt.minute / 1440.0 + dt.second / 86400.0 + dt.microsecond / 86400000000.0

def julian_fraction(dt):
    """Calculate the fractional part of Julian date."""
    return (dt.hour + dt.minute / 60.0 + dt.second / 3600.0 + dt.microsecond / 3600000000.0) / 24.0

def teme_to_ecef(pos_teme, vel_teme, time):
    """
    Convert TEME (True Equator Mean Equinox) coordinates to ECEF.
    This is a simplified conversion - for high precision applications,
    use proper IAU-76/FK5 reduction including nutation and precession.

    Args:
        pos_teme: Position vector in TEME frame (km)
        vel_teme: Velocity vector in TEME frame (km/s)
        time: UTC time

    Returns:
        tuple: (position_ecef, velocity_ecef)
    """

    # Greenwich Mean Sidereal Time (simplified calculation)
    gmst = greenwich_mean_sidereal_time(time)

    # Rotation matrix from TEME to ECEF
    cos_gmst = math.cos(gmst)
    sin_gmst = math.sin(gmst)

    # Rotation matrix
    R = np.array([
        [cos_gmst, sin_gmst, 0],
        [-sin_gmst, cos_gmst, 0],
        [0, 0, 1]
    ])

    # Earth's rotation rate (rad/s)
    omega_earth = 7.2921159e-5

    # Rotation rate matrix
    Omega = np.array([
        [0, omega_earth, 0],
        [-omega_earth, 0, 0],
        [0, 0, 0]
    ])

    # Convert position
    pos_ecef = R @ np.array(pos_teme)

    # Convert velocity (includes effect of Earth's rotation)
    vel_ecef = R @ np.array(vel_teme) + Omega @ pos_ecef

    return pos_ecef.tolist(), vel_ecef.tolist()

def greenwich_mean_sidereal_time(dt):
    """
    Calculate Greenwich Mean Sidereal Time using ERFA library.
    This provides high-precision GMST calculations.

    Args:
        dt: datetime object

    Returns:
        float: GMST in radians
    """

    # Convert datetime to Julian date components
    jd1, jd2 = erfa.dtf2d('UTC', dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second + dt.microsecond/1e6)

    # Calculate GMST using ERFA
    gmst = erfa.gmst82(jd1, jd2)

    return gmst

def main():
    """Main function with example usage."""

    # Example TLE for ISS (International Space Station)
    # You can get current TLEs from https://celestrak.com/
    tle_line1 = "1 25544U 98067A   21001.00000000  .00002182  00000-0  40201-4 0  9990"
    tle_line2 = "2 25544  51.6461 339.2911 0002829  11.2684  93.1426 15.48919103262808"

    # Set start time (current time or specify your own)
    start_time = datetime(2021, 1, 1, 12, 0, 0)  # UTC

    # Duration in seconds (e.g., 300 seconds = 5 minutes)
    duration = 300

    print("TLE Satellite Propagator")
    print("=" * 80)
    print(f"TLE Line 1: {tle_line1}")
    print(f"TLE Line 2: {tle_line2}")
    print(f"Start Time: {start_time} UTC")
    print(f"Duration: {duration} seconds")
    print("=" * 80)

    # Run propagation
    results = tle_to_ecef_propagator(tle_line1, tle_line2, start_time, duration)

    print(f"\nPropagation complete. Generated {len(results)} data points.")

if __name__ == "__main__":
    main()