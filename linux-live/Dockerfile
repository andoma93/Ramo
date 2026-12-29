# Build an x86-64 image using native tools on either amd64 or arm64.
FROM debian:trixie-slim@sha256:faa19aad47c2bab02ff384beff2e98af8a452d6a089015a639b502e123d48979
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        xorriso squashfs-tools gpgv debian-keyring python3 file \
    && rm -rf /var/lib/apt/lists/*
COPY assemble.sh /usr/local/bin/assemble
ENTRYPOINT ["/bin/bash", "/usr/local/bin/assemble"]
