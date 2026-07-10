output "instance_public_ip" {
  description = "Public IP of the EC2 instance running the fraud detection API"
  value       = aws_instance.fraud_api.public_ip
}

output "api_url" {
  description = "URL to reach the API once the container is running"
  value       = "http://${aws_instance.fraud_api.public_ip}:${var.app_port}"
}

output "workspace" {
  description = "Terraform workspace this was applied under (dev/prod)"
  value       = local.workspace
}