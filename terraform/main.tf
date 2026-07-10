locals {
  # terraform.workspace is "default", "dev", or "prod" depending on
  # `terraform workspace select <name>`
  workspace = terraform.workspace == "default" ? "dev" : terraform.workspace
}

# Latest Ubuntu 22.04 AMI, so we don't have to hardcode an AMI ID per region
data "aws_ami" "ubuntu" {
  most_recent = true
  owners      = ["099720109477"] # Canonical

  filter {
    name   = "name"
    values = ["ubuntu/images/hvm-ssd/ubuntu-jammy-22.04-amd64-server-*"]
  }

  filter {
    name   = "virtualization-type"
    values = ["hvm"]
  }
}

resource "aws_key_pair" "deployer" {
  key_name   = "fraud-detection-key-${local.workspace}"
  public_key = file(var.public_key_path)
}

resource "aws_security_group" "fraud_api_sg" {
  name        = "fraud-api-sg-${local.workspace}"
  description = "Allow SSH and API access for the fraud detection service"

  ingress {
    description = "SSH"
    from_port   = 22
    to_port     = 22
    protocol    = "tcp"
    cidr_blocks = [var.ssh_allowed_cidr]
  }

  ingress {
    description = "FastAPI"
    from_port   = var.app_port
    to_port     = var.app_port
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
  }

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }

  tags = {
    Name        = "fraud-api-sg-${local.workspace}"
    Environment = local.workspace
  }
}

resource "aws_instance" "fraud_api" {
  ami                    = data.aws_ami.ubuntu.id
  instance_type          = var.instance_type[local.workspace]
  key_name               = aws_key_pair.deployer.key_name
  vpc_security_group_ids = [aws_security_group.fraud_api_sg.id]

 user_data = <<-EOF
    #!/bin/bash
    curl -fsSL https://get.docker.com -o get-docker.sh
    sh get-docker.sh
    systemctl enable docker
    systemctl start docker
    usermod -aG docker ubuntu
  EOF
  
  tags = {
    Name        = "fraud-api-${local.workspace}"
    Environment = local.workspace
  }
}