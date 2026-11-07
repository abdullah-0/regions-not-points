import asyncio

from vehicle import Vehicle, VehicleTimeout

TAKEOFF_ALTITUDE_M = 5.0
HOVER_SECONDS = 10.0


async def fly_test_flight():
    async with Vehicle() as vehicle:
        print("Waiting for connection")
        await vehicle.connect()

        print("Waiting for global position")
        await vehicle.wait_for_global_position()

        print(f"Taking off to {TAKEOFF_ALTITUDE_M} m")
        await vehicle.take_off(TAKEOFF_ALTITUDE_M)

        print(f"Hovering for {HOVER_SECONDS} s")
        await vehicle.hover(HOVER_SECONDS)

        print("Landing")
        await vehicle.land()
        print("Landed")


if __name__ == "__main__":
    try:
        asyncio.run(fly_test_flight())
    except VehicleTimeout as timeout:
        raise SystemExit(f"Test flight failed: {timeout}")
