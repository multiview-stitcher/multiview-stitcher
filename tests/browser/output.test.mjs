/**
 * Where "Fuse to OME-Zarr" writes, with no browser.
 *
 * Fusing to disk must never delete what is already there. `output.js` decides
 * whether a fusion may start, and `fs-worker.js` answers whether the chosen
 * name is taken. Both run here against an in-memory stand-in for the File
 * System Access API, so the rule is checked end to end: a taken name stops the
 * fusion, and the entry it names is left exactly as it was.
 *
 *   node --test tests/browser/output.test.mjs
 */

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

const here = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(here, "..", "..");
const browserDir = join(repoRoot, "docs", "browser");

// Imported through a data: URL; see placement.test.mjs for why.
const { OutputError, outputNameError, prepareOutput } = await import(
  `data:text/javascript;base64,${readFileSync(join(browserDir, "output.js")).toString("base64")}`
);

/** The subset of the DOMException the File System Access API throws. */
function domError(name) {
  const error = new Error(name);
  error.name = name;
  return error;
}

/** An in-memory FileSystemFileHandle. */
class FakeFile {
  constructor(name, bytes) {
    this.kind = "file";
    this.name = name;
    this.bytes = bytes;
  }
}

/** An in-memory FileSystemDirectoryHandle that records every mutation. */
class FakeDirectory {
  constructor(name, mutations = []) {
    this.kind = "directory";
    this.name = name;
    this.children = new Map();
    this.mutations = mutations;
  }

  async getDirectoryHandle(name, { create = false } = {}) {
    const child = this.children.get(name);
    if (child) {
      if (child.kind !== "directory") throw domError("TypeMismatchError");
      return child;
    }
    if (!create) throw domError("NotFoundError");
    this.mutations.push(`mkdir ${name}`);
    const made = new FakeDirectory(name, this.mutations);
    this.children.set(name, made);
    return made;
  }

  async getFileHandle(name, { create = false } = {}) {
    const child = this.children.get(name);
    if (child) {
      if (child.kind !== "file") throw domError("TypeMismatchError");
      return child;
    }
    if (!create) throw domError("NotFoundError");
    this.mutations.push(`create ${name}`);
    const made = new FakeFile(name, new Uint8Array());
    this.children.set(name, made);
    return made;
  }

  async removeEntry(name) {
    this.mutations.push(`remove ${name}`);
    this.children.delete(name);
  }

  async isSameEntry(other) {
    return other === this;
  }
}

/** fs-worker.js running in its own context, addressed like the page does. */
function startFsWorker() {
  const context = { self: {} };
  context.self.postMessage = () => {
    throw new Error("replies go through the message port");
  };
  vm.createContext(context);
  vm.runInContext(readFileSync(join(browserDir, "fs-worker.js"), "utf8"), context);

  const sent = [];
  const fsRequest = (message) =>
    new Promise((resolvePromise, reject) => {
      sent.push(message.type);
      context.self.onmessage({
        data: {
          ...message,
          port: {
            postMessage(payload) {
              if (payload && payload.error) reject(new Error(payload.error));
              else resolvePromise(payload);
            },
          },
        },
      });
    });
  return { fsRequest, sent };
}

/** A folder already holding the output of an earlier run. */
function folderWithPreviousOutput() {
  const root = new FakeDirectory("results");
  const previous = new FakeDirectory("fused.ome.zarr", root.mutations);
  previous.children.set("zarr.json", new FakeFile("zarr.json", new Uint8Array([1, 2, 3])));
  root.children.set("fused.ome.zarr", previous);
  root.children.set("notes.txt", new FakeFile("notes.txt", new Uint8Array([4])));
  return { root, previous };
}

test("output names must be a single, non-empty path segment", () => {
  for (const name of ["fused.ome.zarr", "run 2.ome.zarr", "a.b-c_d"]) {
    assert.equal(outputNameError(name), null, name);
  }
  for (const name of ["", "out/fused.ome.zarr", "out\\fused.ome.zarr", "/", ".", ".."]) {
    assert.ok(outputNameError(name), `'${name}' should be rejected`);
  }
});

test("a custom name is checked in the picked folder and accepted when free", async () => {
  const { root } = folderWithPreviousOutput();
  const { fsRequest, sent } = startFsWorker();

  const mount = await prepareOutput({
    name: "run 2.ome.zarr",
    pickDirectory: async () => root,
    fsRequest,
    mountId: "m1",
  });

  assert.equal(mount, "m1");
  assert.deepEqual(sent, ["mount", "exists"]);
  // Checking must not create anything.
  assert.deepEqual(root.mutations, []);
  assert.ok(!root.children.has("run 2.ome.zarr"));
});

test("a name that already exists stops the fusion and touches nothing", async () => {
  for (const name of ["fused.ome.zarr", "notes.txt"]) {
    const { root, previous } = folderWithPreviousOutput();
    const { fsRequest, sent } = startFsWorker();

    await assert.rejects(
      prepareOutput({ name, pickDirectory: async () => root, fsRequest, mountId: "m1" }),
      (error) =>
        error instanceof OutputError &&
        error.message === `${name} already exists in the selected folder`,
    );

    assert.deepEqual(sent, ["mount", "exists"], "nothing is removed or written");
    assert.deepEqual(root.mutations, []);
    assert.equal(root.children.get("fused.ome.zarr"), previous);
    assert.deepEqual([...previous.children.keys()], ["zarr.json"]);
    assert.deepEqual([...previous.children.get("zarr.json").bytes], [1, 2, 3]);
    assert.deepEqual([...root.children.get("notes.txt").bytes], [4]);
  }
});

test("an invalid name is refused before the folder picker opens", async () => {
  const { fsRequest, sent } = startFsWorker();
  for (const name of ["", "out/fused.ome.zarr", "out\\fused.ome.zarr"]) {
    let picked = false;
    await assert.rejects(
      prepareOutput({
        name,
        pickDirectory: async () => {
          picked = true;
          return new FakeDirectory("results");
        },
        fsRequest,
        mountId: "m1",
      }),
      OutputError,
    );
    assert.equal(picked, false, `picker opened for '${name}'`);
  }
  assert.deepEqual(sent, []);
});

test("the fs worker reports nested entries and missing parents", async () => {
  const { root } = folderWithPreviousOutput();
  const { fsRequest } = startFsWorker();
  await fsRequest({ type: "mount", mount: "m1", handle: root });

  const exists = async (path) =>
    (await fsRequest({ type: "exists", mount: "m1", path })).exists;
  assert.equal(await exists("fused.ome.zarr"), true);
  assert.equal(await exists("fused.ome.zarr/zarr.json"), true);
  assert.equal(await exists("fused.ome.zarr/missing"), false);
  assert.equal(await exists("missing/zarr.json"), false);
  assert.equal(await exists("notes.txt/below-a-file"), false);
  assert.deepEqual(root.mutations, []);
});
