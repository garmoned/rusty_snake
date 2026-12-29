FROM rust:1.95-slim-bookworm AS builder

WORKDIR /app

# Copy workspace manifests and source crates
COPY Cargo.toml Cargo.lock ./
COPY lib ./lib
COPY server ./server
COPY trainer ./trainer
COPY battler ./battler

# Build the battlesnake server binary in release mode
RUN cargo build --release --package snake_server

FROM debian:bookworm-slim

RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY --from=builder /app/target/release/snake_server /usr/local/bin/snake_server
COPY Rocket.toml ./Rocket.toml
COPY data/models/basic.safetensor ./data/models/basic.safetensor
COPY data/models/standard.safetensor ./data/models/standard.safetensor

CMD ["snake_server"]
