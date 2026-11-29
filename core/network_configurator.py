import logging
from onvif import ONVIFCamera
from domain.models import CameraConfig

logger = logging.getLogger("ONVIFNetwork")


class ONVIFNetworkConfigurator:
    """Consulta interfaces de red y envía configuración IPv4 estática vía ONVIF."""

    @staticmethod
    def _get_device_service(cfg: CameraConfig):
        host = cfg.ptz.host
        if not host:
            raise ValueError("La cámara no tiene configurada una IP Host ONVIF.")
        cam = ONVIFCamera(host, cfg.ptz.port, cfg.ptz.user, cfg.ptz.password)
        return cam.create_devicemgmt_service()

    @classmethod
    def get_network_info(cls, cfg: CameraConfig) -> dict:
        devicemgmt = cls._get_device_service(cfg)
        interfaces = devicemgmt.GetNetworkInterfaces()
        if not interfaces:
            raise RuntimeError("La cámara no reportó interfaces de red ONVIF.")

        iface = interfaces[0]
        ipv4_cfg = getattr(getattr(iface, "IPv4", None), "Config", None)
        dhcp_enabled = bool(getattr(ipv4_cfg, "DHCP", True)) if ipv4_cfg else True

        current_ip = cfg.ptz.host
        prefix_length = 24
        manual_list = getattr(ipv4_cfg, "Manual", None) or []
        from_dhcp = getattr(ipv4_cfg, "FromDHCP", None)

        if not dhcp_enabled and manual_list:
            current_ip = manual_list[0].Address
            prefix_length = int(getattr(manual_list[0], "PrefixLength", 24))
        elif from_dhcp:
            current_ip = from_dhcp.Address
            prefix_length = int(getattr(from_dhcp, "PrefixLength", 24))

        gw_info = devicemgmt.GetNetworkDefaultGateway()
        gateways = getattr(gw_info, "IPv4Address", None) or []

        return {
            "interface_token": iface.token,
            "mac_address": getattr(iface.Info, "HwAddress", "No reportada"),
            "dhcp": dhcp_enabled,
            "ip_address": current_ip,
            "prefix_length": prefix_length,
            "gateway": gateways[0] if gateways else "",
        }

    @classmethod
    def set_static_ip(
        cls,
        cfg: CameraConfig,
        interface_token: str,
        ip_address: str,
        prefix_length: int = 24,
        gateway: str = "",
    ) -> None:
        devicemgmt = cls._get_device_service(cfg)
        req = devicemgmt.create_type("SetNetworkInterfaces")
        req.InterfaceToken = interface_token
        req.NetworkInterface = {
            "Enabled": True,
            "IPv4": {
                "Enabled": True,
                "DHCP": False,
                "Manual": [{"Address": ip_address, "PrefixLength": int(prefix_length)}],
            },
        }
        devicemgmt.SetNetworkInterfaces(req)

        if gateway:
            gw_req = devicemgmt.create_type("SetNetworkDefaultGateway")
            gw_req.IPv4Address = [gateway]
            devicemgmt.SetNetworkDefaultGateway(gw_req)
