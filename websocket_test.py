import asyncio
from websockets.asyncio.client import connect

async def main():
    # max_size=None: the result with components is several MB, over the library's 1 MiB default
    async with connect("ws://localhost:8000/v1/eaqhm-analysis-and-synthesis?includeComponents=true",
                       max_size=None) as ws:
        await ws.send('{"gender": "female"}')
        await ws.send(open("SA19.wav", "rb").read())
        async for msg in ws:
            if isinstance(msg, bytes):
                open("SA19_reconstructed.wav", "wb").write(msg)
            else:
                print(msg)

if __name__ == "__main__":
    asyncio.run(main())