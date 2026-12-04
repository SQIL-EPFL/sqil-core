from abc import ABC, abstractmethod
from time import sleep

from qcodes.instrument import find_or_create_instrument
from qcodes.instrument_drivers.rohde_schwarz import RohdeSchwarzSGS100A

from sqil_core.config_log import logger
from sqil_core.experiment.instruments import Instrument

from .drivers.RohdeSchwarzZNB import RohdeSchwarzZNBBase, ZNBChannel
from .drivers.SignalCore_SC5511A import SignalCore_SC5511A


class RfSource(Instrument, ABC):
    def _default_on_before_sequence(self, *args, sender=None, **kwargs):
        freq = self.get_variable("frequency", sender)
        power = self.get_variable("power", sender)
        if freq:
            self.set_frequency(freq)
        if power:
            self.set_power(power)

    def _default_on_after_experiment(self, *args, sender=None, **kwargs):
        self.turn_off()

    @abstractmethod
    def set_frequency(self, value) -> None:
        pass

    @abstractmethod
    def set_power(self, value) -> None:
        pass

    def turn_on(self) -> None:
        logger.debug(f"Turning on {self.name}")
        self.instrument.turn_on()

    def turn_off(self) -> None:
        logger.debug(f"Turning off {self.name}")
        self.instrument.turn_off()


class SqilRohdeSchwarzSGS100A(RfSource):
    """
    Frequency:
        [1 MHz, 20 GHz], resolution 0.001 Hz
    Power:
        [-120 dB, 25 dBm], resolution 0.01 dB
    """

    def _default_connect(self, *args, **kwargs):
        logger.debug(f"Connecting to {self.name} ({self.model})")
        return find_or_create_instrument(RohdeSchwarzSGS100A, self.name, self.address)

    def _default_disconnect(self, *args, **kwargs):
        logger.debug(f"Disconnecting from {self.name} ({self.model})")
        self.device.close()

    def _default_setup(self, *args, **kwargs):
        logger.debug(f"Setting up {self.name}")
        self.turn_off()
        logger.debug(" -> Turned off")
        self.set_power(-60)
        logger.debug(" -> Power = -60 dBm")

    def set_frequency(self, value) -> None:
        self.device.frequency(value)

    def set_power(self, value) -> None:
        self.device.power(value)

    def turn_on(self) -> None:
        self.device.on()

    def turn_off(self) -> None:
        self.device.off()


class SqilSignalCoreSC5511A(RfSource):
    """
    PORT 1 specifications
    Frequency:
        [100 MHz, 20 GHz], resolution 1 Hz
    Power:
        @ freq < 18 GHz: [-20 dBm, 15 dBm], resolution 0.01 dBm
        @ freq > 18 GHz: [-20 dBm, 10 dBm], resolution 0.01 dBm
    """

    def _default_connect(self, *args, **kwargs):
        logger.debug(f"Connecting to {self.name} ({self.model})")
        return find_or_create_instrument(SignalCore_SC5511A, self.name, self.address)

    def _default_disconnect(self, *args, **kwargs):
        logger.debug(f"Disconnecting from {self.name} ({self.model})")
        self.turn_off()

    def _default_setup(self, *args, **kwargs):
        logger.debug(f"Setting up {self.name}")
        self.turn_off()
        logger.debug(" -> Turned off")
        self.set_power(-40)
        logger.debug(" -> Power = -40 dBm")
        # Phase locking loop
        self.device.do_set_reference_source(1)  # to enable phase locking
        logger.debug(" -> Activated phase locking loop")
        # Flip standby to update the PLL flag in the GUI
        self.device.do_set_standby(True)
        self.device.do_set_standby(False)
        logger.debug(" -> Updated GUI")

    def set_frequency(self, value) -> None:
        # catch exception from rare USB serial bus misreads
        for attempt in range(5):
            try:
                self.device.do_set_frequency(value)
                return True
            except:
                if attempt == 5:
                    logger.debug(
                        f"{self.name} ({self.model}): failed to set frequency after five attempts."
                    )
                    return False
                sleep(0.05)
                logger.debug(
                    f"{self.name} ({self.model}): set_frequency() failed (attempt {attempt+1}). retrying..."
                )

    def set_power(self, value) -> None:
        self.device.power(value)

    def turn_on(self) -> None:
        self.device.do_set_output_status(1)

    def turn_off(self) -> None:
        self.device.do_set_output_status(0)


class SqilVNAasRFsource(RfSource):
    """
    Frequency:
        [1 MHz, 20 GHz], resolution 0.001 Hz
    Power:
        [-120 dB, 25 dBm], resolution 0.01 dB
    """

    def _default_connect(self, *args, **kwargs):
        logger.debug(f"Connecting to {self.name} ({self.model})")
        return find_or_create_instrument(
            RohdeSchwarzZNBBase,
            self.name,
            self.address,
            init_s_params=False,
            reset_channels=False,
        )

    def _default_disconnect(self, *args, **kwargs):
        logger.debug(f"Disconnecting from {self.name} ({self.model})")
        self.device.close()

    def _default_setup(self, *args, **kwargs):
        logger.debug(f"Setting up {self.name}")
        self.turn_off()
        logger.debug(" -> Turned off")
        self.set_power(-60)
        logger.debug(" -> Power = -60 dBm")

    def _set_port1_single_point_frequency(self, freq, channel=1) -> None:
        """Fixed-frequency, single-point sweep on `channel`, with port 1 at exactly level_dbm."""
        self.device.write(f"SENS{channel}:SWE:TYPE CW")  # fixed-frequency (CW) sweep
        self.device.write(f"SENS{channel}:FREQ:CW {freq:.0f}")
        self.device.write(
            f"SENS{channel}:SWE:POIN 1"
        )  # one measurement point                                 # wait until the settings are applied
        return float(self.device.ask(f"SENS{channel}:FREQ:CW?"))

    def set_frequency(self, value) -> None:
        # self.device.frequency(value) ... #used for VNA in S21 measurements
        self._set_port1_single_point_frequency(
            value
        )  # assume correct port setting is active

    def _set_port1_power(self, level_dbm, channel=1):
        """Set port 1 to exactly level_dbm (ONLY mode). Other ports keep the channel power."""
        self.device.write(f"SOUR{channel}:POW1:OFFS {level_dbm:.2f}, ONLY")
        return float(self.device.ask(f"SOUR{channel}:POW1:OFFS?").split(",")[0])

    def set_power(self, value) -> None:
        # self.device.source.power(value)
        # self.device.channels.power(value)

        self._set_port1_power(value)

    def turn_on(self) -> None:
        self.device.rf_on()

    def turn_off(self) -> None:
        self.device.rf_off()


def rf_source_factory(id, config) -> RfSource:
    device_class = None
    model = config.get("model", "")
    if model == "RohdeSchwarzSGS100A":
        device_class = SqilRohdeSchwarzSGS100A
    elif model == "SignalCoreSC5511A":
        device_class = SqilSignalCoreSC5511A
    elif model == "VNAasRFsource":
        device_class = SqilVNAasRFsource
    else:
        raise ValueError(f"Unsupported model: {model}")

    return device_class(id, config)
