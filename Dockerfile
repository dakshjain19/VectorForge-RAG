FROM ubuntu:22.04 AS builder
RUN apt-get update && apt-get install -y --no-install-recommends g++ ca-certificates \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY . .
RUN g++ -std=c++17 -O2 -Wall -Wextra main.cpp -o db -pthread

FROM ubuntu:22.04 AS runner
RUN apt-get update && apt-get install -y --no-install-recommends util-linux \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY --from=builder /app/db .
COPY --from=builder /app/index.html .
COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
RUN mkdir -p /app/data && chmod 0755 /usr/local/bin/docker-entrypoint.sh
ENV SERVER_HOST=0.0.0.0 PUBLIC_DEMO=true
EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]
CMD ["./db"]
