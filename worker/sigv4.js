// AWS Signature Version 4 on WebCrypto, so the Worker needs no AWS SDK.
// Follows the AWS spec: https://docs.aws.amazon.com/IAM/latest/UserGuide/create-signed-request.html
// For every service except S3 the canonical path is URI-encoded once more, so a model id
// sent as /model/a%3Ab/converse is signed as /model/a%253Ab/converse.

const enc = new TextEncoder();

function toHex(buf) {
  return [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

export async function sha256Hex(data) {
  const bytes = typeof data === "string" ? enc.encode(data) : data;
  return toHex(await crypto.subtle.digest("SHA-256", bytes));
}

async function hmac(key, data) {
  const raw = typeof key === "string" ? enc.encode(key) : key;
  const k = await crypto.subtle.importKey("raw", raw, { name: "HMAC", hash: "SHA-256" }, false, ["sign"]);
  return crypto.subtle.sign("HMAC", k, enc.encode(data));
}

// RFC 3986 encoding, as AWS asks: encodeURIComponent leaves !'()* alone, AWS does not.
export function uriEncode(str) {
  return encodeURIComponent(str).replace(/[!'()*]/g, (c) => "%" + c.charCodeAt(0).toString(16).toUpperCase());
}

export function amzDate(now) {
  return now.toISOString().replace(/[:-]|\.\d{3}/g, "");
}

// Returns the headers to send. `headers` are extra headers to sign (lower or any case).
export async function signRequest({
  method,
  url,
  body = "",
  headers = {},
  region,
  service,
  accessKeyId,
  secretAccessKey,
  sessionToken,
  now = new Date(),
  signPayloadHeader = true,
}) {
  const u = new URL(url);
  const date = amzDate(now);
  const day = date.slice(0, 8);
  const payloadHash = await sha256Hex(body);

  const h = {};
  for (const [k, v] of Object.entries(headers)) h[k.toLowerCase()] = String(v).trim().replace(/\s+/g, " ");
  h["host"] = u.host;
  h["x-amz-date"] = date;
  if (signPayloadHeader) h["x-amz-content-sha256"] = payloadHash;
  if (sessionToken) h["x-amz-security-token"] = sessionToken;

  const names = Object.keys(h).sort();
  const canonicalHeaders = names.map((n) => `${n}:${h[n]}\n`).join("");
  const signedHeaders = names.join(";");

  const canonicalUri = service === "s3" ? u.pathname : u.pathname.split("/").map(uriEncode).join("/");
  const params = [...u.searchParams.entries()]
    .map(([k, v]) => [uriEncode(k), uriEncode(v)])
    .sort((a, b) => (a[0] === b[0] ? (a[1] < b[1] ? -1 : 1) : a[0] < b[0] ? -1 : 1));
  const canonicalQuery = params.map(([k, v]) => `${k}=${v}`).join("&");

  const canonicalRequest = [method, canonicalUri, canonicalQuery, canonicalHeaders, signedHeaders, payloadHash].join("\n");
  const scope = `${day}/${region}/${service}/aws4_request`;
  const stringToSign = ["AWS4-HMAC-SHA256", date, scope, await sha256Hex(canonicalRequest)].join("\n");

  const kDate = await hmac("AWS4" + secretAccessKey, day);
  const kRegion = await hmac(kDate, region);
  const kService = await hmac(kRegion, service);
  const kSigning = await hmac(kService, "aws4_request");
  const signature = toHex(await hmac(kSigning, stringToSign));

  const out = { ...h };
  delete out.host; // fetch sets Host itself
  out["authorization"] = `AWS4-HMAC-SHA256 Credential=${accessKeyId}/${scope}, SignedHeaders=${signedHeaders}, Signature=${signature}`;
  return { headers: out, canonicalRequest, stringToSign, signature };
}
