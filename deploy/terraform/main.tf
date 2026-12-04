// Cloud Run, defined as code so the measurement can be rebuilt from nothing.
//
// The whole point of this deployment is to check a claim the study makes on
// paper: that self-hosting only pays above roughly 10.1 million tickets a
// month. That figure assumes a GPU billed by the hour whether traffic arrives
// or not. This service runs on a CPU, scales to zero, and bills per request, so
// the shape of the cost curve should be completely different.
//
// Everything below is sized small on purpose. A bigger instance would answer no
// faster: the model takes about one millisecond and the rest is HTTP.

terraform {
  required_version = ">= 1.5"
  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 6.0"
    }
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
}

// APIs this needs. Terraform will fail with a permissions error rather than a
// useful one if these are off, so enable them here.
resource "google_project_service" "required" {
  for_each = toset([
    "run.googleapis.com",
    "artifactregistry.googleapis.com",
    "cloudbuild.googleapis.com",
  ])
  service            = each.value
  disable_on_destroy = false
}

resource "google_artifact_registry_repository" "images" {
  location      = var.region
  repository_id = var.service_name
  format        = "DOCKER"
  description   = "Container images for the when-small-wins classifier."

  // Images are rebuilt in four seconds from source; keeping old ones only
  // costs storage, which is the one line item that is not free here.
  cleanup_policies {
    id     = "keep-recent"
    action = "KEEP"
    most_recent_versions {
      keep_count = 3
    }
  }

  depends_on = [google_project_service.required]
}

resource "google_cloud_run_v2_service" "classifier" {
  name     = var.service_name
  location = var.region

  // Scale to zero is the entire experiment. With a minimum instance pinned up,
  // this would bill like the rented GPU the study already costed, and the
  // comparison would say nothing new.
  deletion_protection = false

  template {
    scaling {
      min_instance_count = var.min_instances
      max_instance_count = var.max_instances
    }

    // Default is request-based billing, which only charges while a request is
    // in flight. That is what makes the cost curve different from a GPU.
    containers {
      image = var.image

      resources {
        limits = {
          cpu    = var.cpu
          memory = var.memory
        }
        // CPU only while serving. The model needs no background work.
        cpu_idle          = true
        startup_cpu_boost = true
      }

      env {
        name  = "LABEL_COL"
        value = var.label_col
      }
      env {
        name  = "MODEL_DIR"
        value = "/app/model"
      }

      // The container warms the model before reporting ready, so the probe is
      // what keeps a cold instance from taking a real user's request too early.
      startup_probe {
        http_get {
          path = "/health"
        }
        initial_delay_seconds = 1
        period_seconds        = 2
        failure_threshold     = 15
        timeout_seconds       = 3
      }

      liveness_probe {
        http_get {
          path = "/health"
        }
        period_seconds    = 30
        failure_threshold = 3
      }
    }

    // One request per instance would make concurrency the bottleneck instead of
    // the model. Measured locally at 343 tickets/sec on one process.
    max_instance_request_concurrency = var.concurrency
    timeout                          = "30s"
  }

  traffic {
    type    = "TRAFFIC_TARGET_ALLOCATION_TYPE_LATEST"
    percent = 100
  }

  depends_on = [google_project_service.required]
}

// Public, because the point is that anyone can send it a ticket. There is no
// user data here and the model is read-only, so there is nothing to protect.
// If this ever handled real tickets, this block is the first thing to remove.
resource "google_cloud_run_v2_service_iam_member" "public" {
  count    = var.allow_public ? 1 : 0
  name     = google_cloud_run_v2_service.classifier.name
  location = google_cloud_run_v2_service.classifier.location
  role     = "roles/run.invoker"
  member   = "allUsers"
}
