# The vectors and the function table, which both modes read alike, go into the stage both images
# start from, so that the images share their layer. Each mode's copy of the judge below is made
# without them.
FROM scratch AS judge-data
COPY judge/judge_data/audio.data_new judge/judge_data/MyfunctionXTheta.data /judge_data/

FROM verifier-base AS common
ARG DEBIAN_FRONTEND=noninteractive
COPY --chmod=a+rX,a-w --from=judge-data / /opt/frontier/task

# The judge with this task's evaluator (`eval/evaluator.py`), which recomputes the inner products
# of the printed results with the judge's own program (`eval/inner_products.cpp`), where the
# source's judge takes the instance's. It is the judge of both modes.
FROM common AS judge-eval
COPY judge /judge
COPY eval/evaluator.py eval/inner_products.cpp /judge/
RUN echo "006f0cccdf7959a7a20922a8d73e0f7ebc7bb476f8dd7afaed2b490e9adef383  /judge/evaluator.py" | sha256sum --check --strict - \
    && echo "7c73d0434033159cf1ac2707a993e3ba646ee52f200390a0e6218d6c15775ce9  /judge/inner_products.cpp" | sha256sum --check --strict -
RUN rm /judge/judge_data/audio.data_new /judge/judge_data/MyfunctionXTheta.data

# The heap capacities that only the final evaluation measures, and the ground truth of the
# second split's queries, are for the final evaluation alone. The train judge's `evaluator.py`
# and ground-truth file (`train/`) lack them, and are laid over the judge in a stage of its
# own, from which the train judge's image copies the judge, so that they are in none of its
# layers.
FROM judge-eval AS judge-train
COPY train/ /judge/
RUN sed -i 's/^FINAL_ONLY_CAPACITIES = (.\+)$/FINAL_ONLY_CAPACITIES = ()/' /judge/evaluator.py \
    && grep --quiet '^FINAL_ONLY_CAPACITIES = ()$' /judge/evaluator.py

# The train judge's image: the judge without the final-only capacities or the ground truth of
# the second split's queries.
FROM common AS train
COPY --chmod=a+rX,a-w --from=judge-train /judge /opt/frontier/task
USER 65532:65532

# The final judge's image: the judge with this task's evaluator.
FROM common AS eval
COPY --chmod=a+rX,a-w --from=judge-eval /judge /opt/frontier/task
USER 65532:65532
