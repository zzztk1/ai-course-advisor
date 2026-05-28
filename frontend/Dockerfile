FROM node:20-alpine AS build

WORKDIR /app

ARG VITE_API_BASE_URL=/project1
ARG VITE_BASE_PATH=/project1/
ENV VITE_API_BASE_URL=$VITE_API_BASE_URL
ENV VITE_BASE_PATH=$VITE_BASE_PATH

COPY package*.json ./
RUN npm install

COPY . .
RUN npm run build -- --base=${VITE_BASE_PATH}

FROM nginx:1.27-alpine

COPY nginx.conf /etc/nginx/conf.d/default.conf
RUN mkdir -p /usr/share/nginx/html/project1
COPY --from=build /app/dist /usr/share/nginx/html/project1

EXPOSE 80
