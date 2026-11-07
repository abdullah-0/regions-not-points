import asyncio
from contextlib import asynccontextmanager

from mavsdk import System


class VehicleTimeout(Exception):
    pass


@asynccontextmanager
async def _deadline(timeout_s, failure):
    try:
        async with asyncio.timeout(timeout_s):
            yield
    except TimeoutError:
        raise VehicleTimeout(f"{failure} after {timeout_s} s") from None


async def _first_matching(stream, is_satisfied):
    async for value in stream:
        if is_satisfied(value):
            return value


class Vehicle:
    ALTITUDE_TOLERANCE_M = 0.2

    def __init__(self, address="udpin://0.0.0.0:14540"):
        self._address = address
        self._system = System()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exception_details):
        self.disconnect()

    def disconnect(self):
        self._system._stop_mavsdk_server()

    async def connect(self, timeout_s=30):
        async with _deadline(timeout_s, f"No MAVLink connection on {self._address}"):
            await self._system.connect(system_address=self._address)
            await _first_matching(
                self._system.core.connection_state(),
                lambda state: state.is_connected,
            )

    async def wait_for_global_position(self, timeout_s=60):
        async with _deadline(timeout_s, "No global position estimate"):
            await _first_matching(
                self._system.telemetry.health(),
                lambda health: health.is_global_position_ok and health.is_home_position_ok,
            )

    async def take_off(self, altitude_m, timeout_s=60):
        reached_altitude_m = altitude_m - self.ALTITUDE_TOLERANCE_M
        async with _deadline(timeout_s, f"Altitude of {altitude_m} m not reached"):
            await self._system.action.set_takeoff_altitude(altitude_m)
            await self._system.action.arm()
            await self._system.action.takeoff()
            await _first_matching(
                self._system.telemetry.position(),
                lambda position: position.relative_altitude_m >= reached_altitude_m,
            )

    async def hover(self, seconds):
        await asyncio.sleep(seconds)

    async def land(self, timeout_s=90):
        async with _deadline(timeout_s, "Landing not detected"):
            await self._system.action.land()
            await _first_matching(
                self._system.telemetry.in_air(),
                lambda in_air: not in_air,
            )
