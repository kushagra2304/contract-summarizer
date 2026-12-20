# Frontend image (Phase 8). Multi-stage: build with the full toolchain, run
# with only the standalone output. Build from the frontend/ folder.
#
# NEXT_PUBLIC_API_URL is baked into the browser bundle AT BUILD TIME, so it is
# a build argument, not a runtime variable. It is the address the USER'S
# BROWSER uses to reach the API (e.g. http://localhost:8000), not a
# Docker-internal name like http://api:8000.

FROM node:22-alpine AS build
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci
COPY . .
ARG NEXT_PUBLIC_API_URL=http://localhost:8000
ENV NEXT_PUBLIC_API_URL=$NEXT_PUBLIC_API_URL
RUN npm run build

FROM node:22-alpine
WORKDIR /app
ENV NODE_ENV=production PORT=3000 HOSTNAME=0.0.0.0
# Run as the unprivileged "node" user that the base image provides.
COPY --from=build --chown=node:node /app/.next/standalone ./
COPY --from=build --chown=node:node /app/.next/static ./.next/static
COPY --from=build --chown=node:node /app/public ./public
USER node
EXPOSE 3000
CMD ["node", "server.js"]
