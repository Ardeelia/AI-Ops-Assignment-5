import time
import ray
from ray import serve
from eta_ray import build

ray.init(num_cpus=2, ignore_reinit_error=True)
serve.start(http_options={"host": "127.0.0.1", "port": 8005})
serve.run(build(weight=0.2), name="eta_app")
print("Server running on http://127.0.0.1:8005 ... Press Ctrl+C to stop.")

try:
    while True:
        time.sleep(3600)
except KeyboardInterrupt:
    serve.shutdown()
    ray.shutdown()