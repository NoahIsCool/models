use tch::Device;

pub fn get_device(cuda_id: Option<usize>) -> Device {
    if tch::Cuda::is_available() {
        let id = cuda_id.unwrap_or(0);
        println!("device: CUDA({id})");
        Device::Cuda(id)
    } else if tch::utils::has_mps() {
        println!("device: MPS");
        Device::Mps
    } else {
        println!("device: CPU");
        Device::Cpu
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tch::Device;

    #[test]
    fn test_get_device_returns_valid_device() {
        let d = get_device(None);
        // Must be one of the valid variants
        let valid = matches!(d, Device::Cpu | Device::Cuda(_) | Device::Mps);
        assert!(valid, "get_device() returned an unexpected device: {d:?}");
    }
}
