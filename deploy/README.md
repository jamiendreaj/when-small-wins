# Putting it on a real cloud, and reading the real bill

The study in this repository ends at arithmetic. It says self-hosting pays above
roughly **10.1 million tickets a month** at $0.35 per GPU hour.

That figure assumes a GPU rented by the hour whether traffic arrives or not. But
the method that won is 3 MB and answers on a CPU in about a millisecond, so it
can run somewhere that **scales to zero and bills per request**. That is a
different cost structure, and this directory exists to find out how different,
from an invoice rather than a formula.

**The prediction, written down first, as before:** the crossover does not just
move, it stops being the right question. A service that costs nothing while idle
has no fixed monthly floor to amortise, so self-hosting should win at every
volume, and the interesting number becomes cost per ticket rather than a
break-even point. If that turns out to be wrong, the reason will go here next to
it.

## What is here

| | |
|---|---|
| `service/` | the classifier as an HTTP API, instrumented to be measured |
| `terraform/` | Cloud Run, Artifact Registry and a spending cap, as code |
| `loadtest/` | drives it and records cold start, percentiles and tickets served |

## Measured locally first

Before any cloud, on a 2019 Intel MacBook:

| | one at a time | batched, 100 per call |
|---|---|---|
| throughput | 343 tickets/sec | **5,934 tickets/sec** |
| latency p50 | 22.6 ms | 60.7 ms per call |
| latency p99 | 33.5 ms | 96.8 ms per call |

The model itself is about 1 ms of that. Everything else is HTTP and Python, which
is why batching is worth 17x: one request amortises the overhead across a
hundred tickets.

**Cold start is the number that matters on a scale-to-zero platform**, and it is
not small: loading scikit-learn and the model took **3.1 seconds**. The service
makes one throwaway prediction before reporting ready, because without it the
first real request paid 54 ms instead of 1.5 ms while scikit-learn warmed up.
That penalty is not a one-off when instances keep starting from cold.

## Running it

### 0. The spending cap, first

Not last. The risk is never the planned work, it is something left running.

```
gcloud billing accounts list          # note the id, like 01ABCD-2345EF-6789AB
```

Put it in `terraform.tfvars` (below) and Terraform creates a $5 budget that
emails at 50%, 90%, 100% and on forecast. If you skip it there, set it by hand
in the console instead. Do not skip it in both places.

### 1. Install the tools

```
brew install --cask google-cloud-sdk
brew install terraform
gcloud auth login
gcloud auth application-default login
```

Docker is **not** needed: the image is built by Cloud Build from source.

### 2. Create the project and build the model

Create the project in the console, or:

```
gcloud projects create YOUR-PROJECT-ID
gcloud config set project YOUR-PROJECT-ID
```

Then build the model, which is not in this repository because it is derived
from CC BY-NC data:

```
python src/download_data.py
python src/split.py
python src/train_classifier.py --label type      # about four seconds
```

### 3. Build the image

Run from the repository root, not from here, because the Dockerfile copies
`model/` and `deploy/service/`:

```
gcloud builds submit \
  --tag us-central1-docker.pkg.dev/YOUR-PROJECT-ID/when-small-wins/classifier:v1 \
  --config /dev/null -f deploy/service/Dockerfile .
```

If that flag combination is rejected by your gcloud version, the plain form
works too:

```
gcloud builds submit --tag us-central1-docker.pkg.dev/YOUR-PROJECT-ID/when-small-wins/classifier:v1 .
```

with `deploy/service/Dockerfile` copied to the repository root as `Dockerfile`
for the build.

### 4. Deploy

```
cd deploy/terraform
cat > terraform.tfvars <<EOF
project_id      = "YOUR-PROJECT-ID"
image           = "us-central1-docker.pkg.dev/YOUR-PROJECT-ID/when-small-wins/classifier:v1"
billing_account = "01ABCD-2345EF-6789AB"
EOF

terraform init
terraform plan        # read this before applying
terraform apply
```

`terraform plan` is not a formality here. Read what it says it will create, and
confirm `min_instance_count` is **0**. Pinning an instance up removes cold
starts and also removes the finding.

### 5. Measure

Leave it idle for a few minutes first, so the cold start is a real one.

```
python deploy/loadtest/run.py --url $(terraform output -raw service_url) --requests 1000 --workers 16
python deploy/loadtest/run.py --url $(terraform output -raw service_url) --requests 20 --batch 100
```

### 6. Read the bill

Wait a day. Then divide the invoice by `tickets_served` from the load test
results, and compare that against the crossover table in the main README.

That comparison is the entire point. Everything above it is plumbing.

## Taking it down

```
terraform destroy
```

Leaving it up costs nothing while idle, but the container images in Artifact
Registry do cost a few cents a month, which is the one line item here that is
not free.

## Honest status

The service and the load test have been **run and measured locally**, numbers
above.

The Terraform **validates** against the real Google provider schema
(`terraform validate`, provider v6, Terraform 1.17.3), so the resource names and
arguments are right. It has **not been applied**, so nothing here is proof that
a deploy succeeds: quotas, API enablement and IAM all fail at apply time rather
than validate time. Expect to fix something on the first run.

When it has been applied, the measured numbers and whatever had to be corrected
both get written up here, including the bits that did not work.
