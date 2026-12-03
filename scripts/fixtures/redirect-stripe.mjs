import http from 'node:http';
import https from 'node:https';
import { syncBuiltinESMExports } from 'node:module';

// The Stripe Node SDK uses HTTPS requests instead of global Fetch.
const realHttpsRequest = https.request;
https.request = function fixtureStripeRequest(options, ...args) {
  if ((options?.hostname ?? options?.host) !== 'api.stripe.com') {
    return realHttpsRequest.call(this, options, ...args);
  }
  const request = http.request({
    ...options, hostname: '127.0.0.1', port: 3101, protocol: 'http:', agent: false,
    path: '/fixture/stripe' + options.path,
  }, ...args);
  // Stripe waits for the HTTPS socket event before writing its request body.
  request.once('socket', (socket) => socket.once('connect', () => socket.emit('secureConnect')));
  return request;
};
syncBuiltinESMExports();
