/**
 * Choosing where "Fuse to OME-Zarr" writes, with no DOM.
 *
 * Fusing to disk must never delete anything the user already has. An HTTP
 * zarr store cannot list keys, so it cannot replace an existing array cleanly.
 * The output therefore always goes to a new entry: if the chosen name already
 * exists in the chosen folder, the fusion stops before anything is written.
 *
 * Kept apart from app.js so that this rule can be checked from Node
 * (tests/browser/output.test.mjs).
 */

/** A problem with the chosen output, worded for the user. */
export class OutputError extends Error {}

/** Why `name` cannot be used as an output entry name, or null if it can. */
export function outputNameError(name) {
  if (!name) return "Enter a name for the output.";
  if (/[/\\]/.test(name)) {
    return "The output name cannot contain '/' or '\\'.";
  }
  if (name === "." || name === "..") {
    return `'${name}' cannot be used as the output name.`;
  }
  return null;
}

/**
 * Pick, mount and check the folder to fuse into.
 *
 * Throws an OutputError, worded for the user, when the name is invalid (before
 * any picker opens) or already taken in the picked folder. Returns the mount
 * id of the picked folder otherwise.
 *
 * `pickDirectory` opens the folder picker, `fsRequest` talks to fs-worker.js
 * and `mountId` proposes an id for a new mount.
 */
export async function prepareOutput({ name, pickDirectory, fsRequest, mountId }) {
  const invalid = outputNameError(name);
  if (invalid) throw new OutputError(invalid);

  const handle = await pickDirectory();

  // The output directory is mounted like any other, and written through the
  // same service worker that serves reads: one HTTP request per chunk file.
  const { mount } = await fsRequest({ type: "mount", mount: mountId, handle });

  const { exists } = await fsRequest({ type: "exists", mount, path: name });
  if (exists) {
    throw new OutputError(`${name} already exists in the selected folder`);
  }
  return mount;
}
