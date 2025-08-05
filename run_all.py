# run_all.py
import subprocess
import time
import threading

def start_server():
    subprocess.run(["python", "server.py"])

def start_client(cid):
    subprocess.run(["python", "client.py", str(cid)])

if __name__ == "__main__":
    print("🚀 Starting Server and Clients...")

    # Start the server in a background thread
    server_thread = threading.Thread(target=start_server)
    server_thread.start()

    # Give server time to boot
    time.sleep(5)

    # Start clients in parallel threads
    client_threads = []
    for cid in range(3):  # 3 clients
        t = threading.Thread(target=start_client, args=(cid,))
        t.start()
        client_threads.append(t)

    # Wait for all clients to finish
    for t in client_threads:
        t.join()

    # Wait for server to finish
    server_thread.join()
