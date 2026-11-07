# The paper's own image: LaTeX only, apart from the bench image (D-41)
# Pinned by digest: the tag moves upstream
FROM ubuntu:24.04@sha256:68ee22004a9109b44973313b02ff7b1de250f1de0f5ecb628d73f579aaff33ac

ENV DEBIAN_FRONTEND=noninteractive

# --- LaTeX -------------------------------------------------------------
# TeX Live 2023 from Ubuntu 24.04. Elsevier's class for RAS (D-40),
# elsarticle, is in texlive-publishers.
RUN apt-get update && apt-get install -y --no-install-recommends \
      latexmk \
      texlive-latex-recommended texlive-latex-extra texlive-publishers \
      texlive-fonts-recommended texlive-science \
    && rm -rf /var/lib/apt/lists/*

# The default 'ubuntu' user (UID 1000) owns what a build writes
USER ubuntu
WORKDIR /home/ubuntu
