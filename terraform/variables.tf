variable "aws_region" {
  description = "AWS region to deploy into"
  type        = string
  default     = "eu-north-1"
}

variable "instance_type" {
  description = "EC2 instance type per Terraform workspace (dev/prod)"
  type        = map(string)
  default = {
    dev  = "t3.micro"
    prod = "t3.micro"
  }
}

variable "public_key_path" {
  description = "Path to the SSH public key file (the .pub file from ssh-keygen)"
  type        = string
  default     = "../fraud-detection-key.pub"
}

variable "ssh_allowed_cidr" {
  description = "CIDR block allowed to SSH into the instance. Restrict this to your own IP/32 in real use."
  type        = string
  default     = "0.0.0.0/0"
}

variable "app_port" {
  description = "Port the FastAPI container listens on"
  type        = number
  default     = 8000
}