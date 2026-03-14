use tch::Device;

pub fn get_device() -> Device {
    if tch::Cuda::is_available() {
        println!("device: CUDA(0)");
        Device::Cuda(0)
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
        let d = get_device();
        // Must be one of the valid variants
        let valid = matches!(d, Device::Cpu | Device::Cuda(_) | Device::Mps);
        assert!(valid, "get_device() returned an unexpected device: {d:?}");
    }
}
