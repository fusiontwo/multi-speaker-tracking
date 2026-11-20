# Original
# nvidia-docker run -v `pwd`:`pwd` -w `pwd` --shm-size=32G -i -t pykaldi2docker/horovod-pykaldi:libcss.v1.0

# Modified

#!/bin/sh

/usr/bin/docker run --gpus all \
  -v "$(pwd):$(pwd)" \
  -w "$(pwd)" \
  --shm-size=32G \
  -it \
  pykaldi2docker/horovod-pykaldi:libcss.v1.0