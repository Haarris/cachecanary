import { test } from "node:test";
import assert from "node:assert/strict";
import { signRequest, uriEncode } from "../sigv4.js";

// AWS SigV4 test suite case "get-vanilla" (aws-sig-v4-test-suite).
test("matches the AWS get-vanilla test vector", async () => {
  const r = await signRequest({
    method: "GET",
    url: "https://example.amazonaws.com/",
    region: "us-east-1",
    service: "service",
    accessKeyId: "AKIDEXAMPLE",
    secretAccessKey: "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY",
    now: new Date("2015-08-30T12:36:00Z"),
    signPayloadHeader: false,
  });
  assert.equal(r.signature, "5fa00fa31553b73ebf1942676e86291e8372ff2a2260956d9b8aae1d763fbf31");
  assert.equal(
    r.headers.authorization,
    "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, SignedHeaders=host;x-amz-date, Signature=5fa00fa31553b73ebf1942676e86291e8372ff2a2260956d9b8aae1d763fbf31",
  );
});

test("non-S3 paths are encoded a second time when signing", async () => {
  const r = await signRequest({
    method: "POST",
    url: "https://bedrock-runtime.us-east-2.amazonaws.com/model/" + encodeURIComponent("a.b:0") + "/converse",
    body: "{}",
    region: "us-east-2",
    service: "bedrock",
    accessKeyId: "AKID",
    secretAccessKey: "secret",
    now: new Date("2026-12-09T00:00:00Z"),
  });
  assert.equal(r.canonicalRequest.split("\n")[1], "/model/a.b%253A0/converse");
});

test("session token is signed when present, host is not returned", async () => {
  const r = await signRequest({
    method: "POST",
    url: "https://bedrock-runtime.us-east-2.amazonaws.com/model/x/converse",
    body: "{}",
    region: "us-east-2",
    service: "bedrock",
    accessKeyId: "AKID",
    secretAccessKey: "secret",
    sessionToken: "TOKEN",
  });
  assert.equal(r.headers["x-amz-security-token"], "TOKEN");
  assert.match(r.headers.authorization, /SignedHeaders=host;x-amz-content-sha256;x-amz-date;x-amz-security-token,/);
  assert.equal(r.headers.host, undefined);
});

test("uriEncode follows RFC 3986", () => {
  assert.equal(uriEncode("a b!*'()"), "a%20b%21%2A%27%28%29");
});
