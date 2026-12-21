# Adds Qwen Code 0.30.6, Qwen's coding agent, as its npm package holds it, and the Node.js it runs
# on, to the image its build names `base`, at /harness/qwen-code-0.30.6 and /harness/node-26.15.1,
# in two layers of their own, laid out as `harness/codex/layer/Dockerfile` lays out Codex's: owned
# by root, read-only.
#
# The build's named context `node` is the image of `node()` in `harness/node/node.star`. The
# package is Qwen Code bundled. Of its optional packages it needs only
# `@qwen-code/native-linux-x64`, for the ripgrep its search runs, a static executable; the others
# serve its interactive terminal, the clipboard, images and voice.

FROM node AS qwen-code-0.30.6
# The packages' tarballs from npm's registry, whose `sha512` integrity they also match.
ADD --checksum=sha256:cac81bc88cb8b262ae89eca119a332c28dd4e83870998294c4578dc1061f5a66 https://registry.npmjs.org/@qwen-code/qwen-code/-/qwen-code-0.30.6.tgz /qwen-code.tgz
ADD --checksum=sha256:1b2688f58cca4b1261379b6c30be005ba3c83bdeb48a85d60670dfc9c458efdf https://registry.npmjs.org/@qwen-code/native-linux-x64/-/native-linux-x64-0.30.6.tgz /native.tgz
# Qwen Code finds the native package in its own `node_modules`, at the version its `package.json`
# names. Of that package it keeps the manifest, the licence and ripgrep, and leaves out the
# helpers of its sandbox and its session search, which Qwen Code does without.
RUN mkdir --parents /layer/harness/qwen-code-0.30.6/node_modules/@qwen-code/native-linux-x64 && tar --extract --gzip --file /qwen-code.tgz --directory /layer/harness/qwen-code-0.30.6 --strip-components=1 --no-same-owner && tar --extract --gzip --file /native.tgz --directory /layer/harness/qwen-code-0.30.6/node_modules/@qwen-code/native-linux-x64 --strip-components=1 --no-same-owner package/package.json package/LICENSE package/vendor/ripgrep && chmod --recursive a=rX /layer/harness
FROM base
COPY --link --from=node --chown=0:0 /out/ /
COPY --link --from=qwen-code-0.30.6 --chown=0:0 /layer/ /
