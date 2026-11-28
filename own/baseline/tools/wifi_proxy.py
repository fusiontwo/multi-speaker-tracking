"""Local HTTP CONNECT proxy whose outgoing sockets are bound to the Wi-Fi interface (the wired link is 10 Mb/s).

    python3 wifi_proxy.py [port=8899] [interface=wlp9s0]

Listens on 127.0.0.1 only.  Tools that cannot choose an interface (uv, pip, huggingface_hub) use it through
HTTPS_PROXY=http://127.0.0.1:8899 HTTP_PROXY=http://127.0.0.1:8899.
"""
import asyncio
import socket
import sys

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8899
DEVICE = (sys.argv[2] if len(sys.argv) > 2 else 'wlp9s0').encode()


async def pipe(reader, writer):
    try:
        while data := await reader.read(1 << 16):
            writer.write(data)
            await writer.drain()
    except (ConnectionError, asyncio.CancelledError, OSError):
        pass
    finally:
        try:
            writer.close()
        except OSError:
            pass


async def connect(host, port):
    last = None
    for family, kind, proto, _, address in await asyncio.get_running_loop().getaddrinfo(host, port, family=socket.AF_INET, type=socket.SOCK_STREAM):
        sock = socket.socket(family, kind, proto)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_BINDTODEVICE, DEVICE)
            sock.setblocking(False)
            await asyncio.wait_for(asyncio.get_running_loop().sock_connect(sock, address), 20)
            return await asyncio.open_connection(sock=sock)
        except OSError as error:
            last = error
            sock.close()
    raise last or OSError('no address')


async def handle(reader, writer):
    try:
        head = await asyncio.wait_for(reader.readuntil(b'\r\n\r\n'), 30)
        method, target, _ = head.split(b'\r\n', 1)[0].split(b' ', 2)
        if method != b'CONNECT':
            writer.write(b'HTTP/1.1 405 Method Not Allowed\r\n\r\n')
            await writer.drain()
            writer.close()
            return
        host, _, port = target.decode().rpartition(':')
        remote_reader, remote_writer = await connect(host, int(port))
        writer.write(b'HTTP/1.1 200 Connection established\r\n\r\n')
        await writer.drain()
        await asyncio.gather(pipe(reader, remote_writer), pipe(remote_reader, writer))
    except Exception:
        try:
            writer.write(b'HTTP/1.1 502 Bad Gateway\r\n\r\n')
            writer.close()
        except OSError:
            pass


async def main():
    server = await asyncio.start_server(handle, '127.0.0.1', PORT)
    async with server:
        await server.serve_forever()

asyncio.run(main())
