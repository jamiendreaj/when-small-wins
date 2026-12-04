variable "project_id" {
  description = "Google Cloud project id. Create the project first; Terraform does not."
  type        = string
}

variable "region" {
  description = "us-central1 is the region the free tier is quoted against."
  type        = string
  default     = "us-central1"
}

variable "service_name" {
  type    = string
  default = "when-small-wins"
}

variable "image" {
  description = <<-EOT
    Full image reference, for example
    us-central1-docker.pkg.dev/PROJECT/when-small-wins/classifier:v1
    Build it with the gcloud command in deploy/README.md, which uses Cloud Build
    so Docker is not needed locally.
  EOT
  type        = string
}

variable "label_col" {
  description = "'type' is the clean label, 'queue' the dirty one."
  type        = string
  default     = "type"

  validation {
    condition     = contains(["type", "queue"], var.label_col)
    error_message = "label_col must be 'type' or 'queue'; those are the two columns the study measured."
  }
}

variable "min_instances" {
  description = <<-EOT
    Keep this at 0. Scaling to zero is the experiment: it is what makes the cost
    curve different from the rented GPU the study already costed. Setting it to
    1 removes cold starts and also removes the finding.
  EOT
  type        = number
  default     = 0
}

variable "max_instances" {
  description = "A ceiling so a runaway load test cannot run up a bill."
  type        = number
  default     = 5
}

variable "cpu" {
  type    = string
  default = "1"
}

variable "memory" {
  description = "The model is 3 MB; scikit-learn and numpy are what need the room."
  type        = string
  default     = "512Mi"
}

variable "concurrency" {
  description = "Requests served at once per instance. Measured 343/sec locally on one process."
  type        = number
  default     = 80
}

variable "allow_public" {
  description = "Public invoker. There is no user data here and the model is read-only."
  type        = bool
  default     = true
}

variable "billing_account" {
  description = <<-EOT
    Billing account id, like 01ABCD-2345EF-6789AB. Find it with:
        gcloud billing accounts list
    Leave empty to skip the budget resource, but then set the budget by hand in
    the console. Do not skip it in both places.
  EOT
  type        = string
  default     = ""
}

variable "budget_amount" {
  description = "Monthly cap in whole units. This workload should cost close to nothing."
  type        = number
  default     = 5
}

variable "budget_currency" {
  description = "Must match the billing account's currency or the budget is rejected."
  type        = string
  default     = "USD"
}
