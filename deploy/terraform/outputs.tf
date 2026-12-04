output "service_url" {
  description = "Point the load test at this."
  value       = google_cloud_run_v2_service.classifier.uri
}

output "next_steps" {
  description = "What to run once this has applied."
  value = <<-EOT

    1. Check it is up:
         curl ${google_cloud_run_v2_service.classifier.uri}/health

    2. Classify one ticket:
         curl -X POST ${google_cloud_run_v2_service.classifier.uri}/predict \
           -H 'content-type: application/json' \
           -d '{"text":"my laptop will not boot after the latest update"}'

    3. Measure it. Run this one FIRST, on a service that has been idle a few
       minutes, so the cold start is real:
         python deploy/loadtest/run.py --url ${google_cloud_run_v2_service.classifier.uri} --requests 1000 --workers 16

    4. Then batched, which is where this model gets absurdly cheap:
         python deploy/loadtest/run.py --url ${google_cloud_run_v2_service.classifier.uri} --requests 20 --batch 100

    5. Wait a day, read the real bill, divide it by tickets_served, and compare
       the result with the crossover table in the README. That comparison is
       the point of this whole deployment.

  EOT
}

output "artifact_registry" {
  description = "Where to push the image."
  value       = "${google_artifact_registry_repository.images.location}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.images.repository_id}"
}
